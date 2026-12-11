"""Simulated activation quantization for the Light-T2M denoiser (Phase B3, W8A8).

Weight quantization is baked into checkpoints (``tools/quantize_ckpt.py``). Activation
quantization cannot be, so it is applied through forward pre-hooks: the *input* of every
quantized matmul layer is replaced by its quantize -> dequantize value (per-tensor,
asymmetric, ``bits`` levels). The model's code is not touched.

Where it is applied ("quantization points"):

* every ``nn.Linear`` and ``nn.Conv1d`` that is called as a module: its input;
* each Mamba block's ``in_proj``: Mamba applies that weight by matmul on the block input,
  so the block input is quantized instead (it feeds nothing else inside the block).

What stays in floating point (returned by ``quant_points`` and written to the manifest):

* inside Mamba: the inputs of ``conv1d`` and ``dt_proj`` (their weights go straight to
  kernels / a raw matmul and cannot be reached by a hook), and the whole selective scan;
* every normalisation layer, activation function and residual addition;
* embeddings, the sampler arithmetic, classifier-free guidance, the text encoder.

Ranges come from ``ActCalibrator``, which records, per layer and per sampler step, the
min / max and the 0.1 / 99.9 and 0.01 / 99.99 percentiles of the inputs while the model's
own sampler runs. Modes:

    minmax       one range per layer: min and max over all steps
    pct          one range per layer: 0.01 / 99.99 percentile, envelope over steps
    pct999       same with 0.1 / 99.9
    minmax_step  a separate min-max range for every sampler step
    pct_step     a separate 0.01 / 99.99 range for every sampler step

Mamba must run its module-by-module path while hooks are active
(``haarq.ptq_calib.slow_path``); its fused kernel bypasses the layers.
"""
from __future__ import annotations

import json
import re
from typing import Dict, List, Tuple

import torch
import torch.nn as nn

MODES = ("minmax", "pct", "pct999", "minmax_step", "pct_step")
_Q = (0.001, 0.0001, 0.999, 0.9999)             # lo999, lo9999, hi999, hi9999
_FIELDS = ("min", "max", "lo999", "lo9999", "hi999", "hi9999")
_SUBSAMPLE = 200_000                            # elements per call used for percentiles

STATIC_FP_OPS = [
    "Mamba selective scan (state update with A, B, C, D, dt bias, softplus)",
    "all normalisation layers (LayerNorm / RMSNorm / GroupNorm) and their fused residual adds",
    "activation functions (SiLU, GELU ...), residual additions, concatenations",
    "positional embedding, sinusoidal timestep embedding",
    "output of the final projection (the predicted motion)",
    "sampler arithmetic (UniPC), classifier-free guidance combination",
    "CLIP text encoder",
]


def is_mamba(m: nn.Module) -> bool:
    return all(isinstance(getattr(m, a, None), nn.Module) for a in ("in_proj", "conv1d", "x_proj", "dt_proj"))


def quant_points(root: nn.Module, prefix: str = "denoiser.") -> Tuple[List[tuple], List[str]]:
    """-> ([(state_dict key, module to hook)], [keys whose input stays floating point])."""
    modules = dict(root.named_modules())
    mamba = [n for n, m in modules.items() if is_mamba(m)]
    inside = {f"{n}.{c}" if n else c: c for n in mamba for c in ("in_proj", "conv1d", "dt_proj")}
    points, skipped = [], []
    for name, m in modules.items():
        if name in mamba:
            points.append((f"{prefix}{name + '.' if name else ''}in_proj.weight", m))
        elif isinstance(m, (nn.Linear, nn.Conv1d)):
            key = f"{prefix}{name}.weight"
            if name in inside:
                if inside[name] != "in_proj":
                    skipped.append(key)
            else:
                points.append((key, m))
    return points, skipped


def fp_modules(root: nn.Module) -> List[str]:
    """Parameterised modules that are not matmul layers (norms etc.), as 'name: Type'."""
    out = []
    for name, m in root.named_modules():
        own = any(True for _ in m.parameters(recurse=False))
        if own and not isinstance(m, (nn.Linear, nn.Conv1d)) and not is_mamba(m):
            out.append(f"{name}: {type(m).__name__}")
    return out


class _StepClock:
    """Counts denoiser calls. One call = one sampler step (cond + uncond are batched)."""

    def __init__(self, root: nn.Module):
        self.step = -1
        self.handle = root.register_forward_pre_hook(self._tick)

    def _tick(self, module, inputs):
        self.step += 1

    def reset(self):
        self.step = -1


class ActCalibrator:
    """Context manager: records input statistics per quantization point and sampler step.
    Call ``new_sample()`` before every ``sample_motion``. ``padding``
    (``haarq.padding_rows.PaddingRows``, same prefix) leaves discarded padded rows out of
    the ranges; the MAC counts still include them, since they are computed."""

    def __init__(self, root: nn.Module, prefix: str = "denoiser.", padding=None, rotate: str = ""):
        self.root, self.prefix, self.padding = root, prefix, padding
        self.points, self.skipped = quant_points(root, prefix)
        # keys whose input is recorded after a Hadamard rotation (haarq.hadamard; simulated Quamba-style)
        self.rotate = re.compile(rotate) if rotate else None
        self.acc: Dict[str, Dict[int, list]] = {k: {} for k, _ in self.points}
        self.rows: Dict[str, int] = {k: 0 for k, _ in self.points}   # weight applications
        self.steps_per_sample: List[int] = []
        self._handles = []

    def __enter__(self):
        if self.padding is not None:
            self.padding.__enter__()
        self.clock = _StepClock(self.root)
        self._handles = [self.clock.handle] + [
            m.register_forward_pre_hook(self._hook(k, m)) for k, m in self.points]
        return self

    def __exit__(self, *exc):
        self._close_sample()
        for h in self._handles:
            h.remove()
        self._handles = []
        if self.padding is not None:
            self.padding.__exit__(*exc)

    def _close_sample(self):
        if self.clock.step >= 0:
            self.steps_per_sample.append(self.clock.step + 1)

    def new_sample(self):
        self._close_sample()
        self.clock.reset()

    def _hook(self, key, m):
        rot = self.rotate is not None and self.rotate.search(key) is not None and isinstance(m, nn.Linear)

        def hook(module, inputs):
            x0 = inputs[0]
            if rot:
                from .hadamard import rotate as _rotate
                x0 = _rotate(x0)
            if isinstance(m, nn.Conv1d):               # one application per output position
                l_out = (x0.shape[-1] + 2 * m.padding[0] - m.kernel_size[0]) // m.stride[0] + 1
                self.rows[key] += x0.shape[0] * l_out
            else:                                      # Linear, or a Mamba block's in_proj
                self.rows[key] += x0.numel() // x0.shape[-1]
            x = x0.detach().float()
            if self.padding is not None:
                # rows in (batch, position) order: a conv's input is (B, C, L)
                xr = x.transpose(1, 2) if isinstance(m, nn.Conv1d) else x
                xr = xr.reshape(-1, xr.shape[-1])
                keep = self.padding.keep(key, xr.shape[0])
                if keep is not None:
                    x = xr[keep]
            x = x.reshape(-1)
            sub = x[:: max(1, x.numel() // _SUBSAMPLE)]
            q = torch.quantile(sub, torch.tensor(_Q, device=sub.device, dtype=sub.dtype))
            row = self.acc[key].setdefault(max(self.clock.step, 0),
                                           [float("inf"), float("-inf"), 0.0, 0.0, 0.0, 0.0, 0])
            row[0] = min(row[0], float(x.min()))
            row[1] = max(row[1], float(x.max()))
            for i in range(4):
                row[2 + i] += float(q[i])
            row[6] += 1
        return hook

    @property
    def n_steps(self) -> int:
        return max((max(d) + 1 for d in self.acc.values() if d), default=0)

    def result(self) -> Dict[str, dict]:
        """key -> {min, max, lo999, lo9999, hi999, hi9999: [per step], calls: [per step]}."""
        S, out = self.n_steps, {}
        for key, by_step in self.acc.items():
            if len(by_step) != S:
                continue                                   # point never (or not always) reached
            rows = [by_step[s] for s in range(S)]
            out[key] = {"min": [r[0] for r in rows], "max": [r[1] for r in rows],
                        **{f: [r[2 + i] / r[6] for r in rows] for i, f in enumerate(_FIELDS[2:])},
                        "calls": [r[6] for r in rows]}
        return out


def mac_counts(root: nn.Module, cal: "ActCalibrator") -> Dict[str, float]:
    """Multiply-accumulates of every weight layer during the calibration run, by key:
    (number of times the weight was applied) x (weight elements). Mamba's ``conv1d`` and
    ``dt_proj`` are applied once per token of their block, like its ``in_proj``. The
    selective scan's own arithmetic is not a weight matmul and is not counted."""
    sd = {f"{cal.prefix}{k}": v for k, v in root.state_dict().items()}
    macs = {k: float(cal.rows[k] * sd[k].numel()) for k, _ in cal.points}
    for k in cal.skipped:
        sibling = k.rsplit(".", 2)[0] + ".in_proj.weight"
        macs[k] = float(cal.rows.get(sibling, 0) * sd[k].numel())
    return macs


def fp_mac_fraction(macs: Dict[str, float], fp_keys) -> float:
    """Share of the weight-layer MACs whose input activations stay in floating point."""
    total = sum(macs.values())
    return sum(macs.get(k, 0.0) for k in fp_keys) / total if total else float("nan")


def parse_act_spec(spec: str) -> dict:
    """``mode:bits[:option...]`` -> dict. Options: ``skip=REGEX`` (layer inputs kept FP),
    ``steps=A-B`` (0-based sampler steps to quantize), ``fp16=A-B`` (steps rounded to half
    precision). A bare third field is a skip regex (older form)."""
    parts = spec.split(":")
    out = {"mode": parts[0], "bits": int(parts[1]), "skip": "", "steps": None, "fp16_steps": None, "rotate": ""}
    rng = lambda v: list(range(int(v.split("-")[0]), int(v.split("-")[-1]) + 1))
    for p in parts[2:]:
        if p.startswith("steps="):
            out["steps"] = rng(p[6:])
        elif p.startswith("fp16="):
            out["fp16_steps"] = rng(p[5:])
        elif p.startswith("rot="):
            out["rotate"] = p[4:]
        elif p.startswith("skip="):
            out["skip"] = p[5:]
        elif p:
            out["skip"] = p
    return out


def ranges_for(layer: dict, mode: str) -> Tuple[List[float], List[float]]:
    """Per-step (lo, hi) of one layer under ``mode``; 0 is always inside the range so
    that zero padding is represented exactly."""
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; choose from {MODES}")
    base = mode.replace("_step", "")
    lo_k, hi_k = {"minmax": ("min", "max"), "pct": ("lo9999", "hi9999"),
                  "pct999": ("lo999", "hi999")}[base]
    lo, hi = list(layer[lo_k]), list(layer[hi_k])
    if not mode.endswith("_step"):
        lo, hi = [min(lo)] * len(lo), [max(hi)] * len(hi)
    return [min(v, 0.0) for v in lo], [max(v, 0.0) for v in hi]


def fake_quant(x: torch.Tensor, lo: float, hi: float, bits: int = 8) -> torch.Tensor:
    """Asymmetric uniform quantize -> dequantize with 2^bits levels on [lo, hi]."""
    levels = float((1 << int(bits)) - 1)
    scale = (hi - lo) / levels
    if scale <= 0:
        return x
    zero = round(-lo / scale)
    q = torch.clamp(torch.round(x / scale) + zero, 0.0, levels)
    return ((q - zero) * scale).to(x.dtype)


class ActQuantizer:
    """Installs the fake-quant hooks. ``remove()`` restores the floating-point model.

    The sampler step is the denoiser call count modulo ``n_steps``, so every sampling run
    must make exactly ``n_steps`` denoiser calls (checked at calibration time).
    """

    def __init__(self, root: nn.Module, stats: Dict[str, dict], mode: str, bits: int = 8,
                 prefix: str = "denoiser.", skip: str = "", steps=None, fp16_steps=None, rotate: str = ""):
        self.bits, self.mode, self.calls = int(bits), mode, 0
        self.steps = None if steps is None else set(steps)   # sampler steps to quantize (all if None)
        # steps whose activations are rounded to half precision instead (an FP16 engine for
        # those steps); a model of FP16 at the same points, not of FP16 arithmetic inside layers
        self.fp16_steps = set(fp16_steps or [])
        rot_rx = re.compile(rotate) if rotate else None   # keys quantized in a Hadamard-rotated basis (simulated)
        self.rotated = []
        points, self.skipped = quant_points(root, prefix)
        if skip:                                   # regex of points to leave in floating point
            rx = re.compile(skip)
            self.skipped = self.skipped + [k for k, _ in points if rx.search(k)]
            points = [(k, m) for k, m in points if not rx.search(k)]
        self.missing = [k for k, _ in points if k not in stats]
        self.n_steps = len(next(iter(stats.values()))["min"])
        self._handles = [root.register_forward_pre_hook(self._tick)]
        self.keys = []
        for key, m in points:
            if key in stats:
                lo, hi = ranges_for(stats[key], mode)
                parts = stats[key].get("parts")            # split ranges (haarq.brecq, shortcut splitting)
                if rot_rx is not None and rot_rx.search(key) and isinstance(m, nn.Linear):
                    hook = self._rot_hook(lo, hi)
                    self.rotated.append(key)
                else:
                    hook = self._hook(lo, hi) if not parts else self._split_hook(parts)
                self._handles.append(m.register_forward_pre_hook(hook))
                self.keys.append(key)

    def _tick(self, module, inputs):
        self.step = self.calls % self.n_steps
        self.calls += 1

    def _hook(self, lo, hi):
        def hook(module, inputs):
            s = self.step
            if s in self.fp16_steps:
                return (inputs[0].half().to(inputs[0].dtype),) + tuple(inputs[1:])
            if self.steps is not None and s not in self.steps:
                return None
            return (fake_quant(inputs[0], lo[s], hi[s], self.bits),) + tuple(inputs[1:])
        return hook

    def _rot_hook(self, lo, hi):
        """Quantize the input in the Hadamard basis with ranges recorded there, then rotate back: x -> Q(x H) H^T."""
        from .hadamard import hadamard

        def hook(module, inputs):
            s = self.step
            x = inputs[0]
            if s in self.fp16_steps:
                return (x.half().to(x.dtype),) + tuple(inputs[1:])
            if self.steps is not None and s not in self.steps:
                return None
            H = hadamard(x.shape[-1], x.device, x.dtype)
            return (fake_quant(x @ H, lo[s], hi[s], self.bits) @ H.T,) + tuple(inputs[1:])
        return hook

    def _split_hook(self, parts):
        """One range per part of the last dimension, the same on every step: the learned ranges of block
        reconstruction for an input that is a concatenation (``parts`` [{width, min, max}])."""
        widths = [int(p["width"]) for p in parts]
        rng = [(min(float(p["min"]), 0.0), max(float(p["max"]), 0.0)) for p in parts]

        def hook(module, inputs):
            s = self.step
            x = inputs[0]
            if s in self.fp16_steps:
                return (x.half().to(x.dtype),) + tuple(inputs[1:])
            if self.steps is not None and s not in self.steps:
                return None
            y = torch.cat([fake_quant(c, lo, hi, self.bits) for c, (lo, hi) in zip(torch.split(x, widths, dim=-1), rng)], dim=-1)
            return (y,) + tuple(inputs[1:])
        return hook

    def remove(self):
        for h in self._handles:
            h.remove()
        self._handles = []


def save_act_stats(path, stats: Dict[str, dict], meta: dict) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"meta": meta, "layers": stats}, fh, indent=1)


def load_act_stats(path):
    with open(path, encoding="utf-8") as fh:
        blob = json.load(fh)
    return blob["layers"], blob.get("meta", {})
