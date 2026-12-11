"""Block reconstruction (BRECQ; Li et al., ICLR 2021): the calibration step of full Q-Diffusion (Li et al.,
ICCV 2023) and of TFMQ-DM (Huang et al., CVPR 2024).

The layer-wise baseline (``haarq.ptq.quant_adaround``) rounds each weight layer on its own against that
layer's output error, computed from the input second moment. Here every weight layer of a *block* is
rounded jointly against the block's output on real calibration inputs, so errors of one layer can be
compensated by the next. Optionally the input activations of the block's layers get learned step sizes
(LSQ) afterwards, with the weights fixed, and inputs that are concatenations of two tensors with different
ranges get one quantizer per part (Q-Diffusion's shortcut splitting).

Model-agnostic pieces (tested in ``tests/test_brecq.py`` on synthetic blocks):

    SoftRound      weight parametrization: per-row MSE scale as the layer-wise AdaRound, each weight learns
                   floor or ceil through a rectified sigmoid; modes soft / hard / nearest
    attach/detach  put SoftRound on every Linear / Conv1d of a block, and bake the result back
    LSQ, ActHooks  learned-step asymmetric fake quantization of layer inputs (straight-through rounding),
                   with an optional split of the last dimension
    reconstruct    the weight loop; reconstruct_act the activation loop

``tools/brecq_quant.py`` applies them to Light-T2M (12 blocks: per stage two LocalModules and a MixedModule).
"""
from __future__ import annotations

import math
import time
from contextlib import contextmanager
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from torch.nn.utils import parametrize

from . import ptq

ZETA, GAMMA = 1.1, -0.1


class SoftRound(nn.Module):
    """Parametrization of a Linear / Conv1d weight (out, ...): q = clamp(floor(W/s) + r, -qmax, qmax) * s with a
    per-output-row scale s (MSE clip, as ``ptq.quant_adaround``). ``mode``: ``soft`` r = h(alpha) in [0, 1],
    ``hard`` r = [h >= 0.5], ``nearest`` plain rounding. At the start h equals the fractional part, so the soft
    weight equals the original (up to clipping)."""

    def __init__(self, w: torch.Tensor, bits: int):
        super().__init__()
        self.shape = tuple(w.shape)
        flat = w.detach().float().reshape(w.shape[0], -1)
        self.qmax = ptq.qmax_of(bits)
        s = ptq.mse_scales(flat, bits)
        s = torch.where(s > 0, s, torch.ones_like(s))
        floor = torch.floor(flat / s)
        frac = (flat / s - floor).clamp(1e-4, 1 - 1e-4)
        self.register_buffer("s", s)
        self.register_buffer("floor", floor)
        self.register_buffer("nearest_q", torch.clamp(torch.round(flat / s), -self.qmax, self.qmax))
        self.alpha = nn.Parameter(-torch.log((ZETA - GAMMA) / (frac - GAMMA) - 1))
        self.mode = "soft"

    def h(self) -> torch.Tensor:
        return torch.clamp(torch.sigmoid(self.alpha) * (ZETA - GAMMA) + GAMMA, 0, 1)

    def forward(self, _w: torch.Tensor) -> torch.Tensor:
        if self.mode == "nearest":
            q = self.nearest_q
        else:
            r = (self.h() >= 0.5).to(self.floor.dtype) if self.mode == "hard" else self.h()
            q = torch.clamp(self.floor + r, -self.qmax, self.qmax)
        return (q * self.s).reshape(self.shape)

    def round_loss(self, b: float) -> torch.Tensor:
        return (1 - (2 * self.h() - 1).abs().pow(b)).sum()


def weight_layers(block: nn.Module, skip: Callable[[str], bool] = lambda n: False) -> List[Tuple[str, nn.Module]]:
    """(name, module) of every Linear / Conv1d in ``block`` with a weight of 2 or more dims."""
    return [(n, m) for n, m in block.named_modules()
            if isinstance(m, (nn.Linear, nn.Conv1d)) and m.weight.dim() >= 2 and not skip(n)]


def attach(block: nn.Module, bits: int, skip: Callable[[str], bool] = lambda n: False) -> Dict[str, SoftRound]:
    """SoftRound on every weight layer of ``block``; other parameters are frozen."""
    for p in block.parameters():
        p.requires_grad_(False)
    out = {}
    for n, m in weight_layers(block, skip):
        sr = SoftRound(m.weight, bits).to(m.weight.device)
        parametrize.register_parametrization(m, "weight", sr)
        out[n] = sr
    return out


def set_mode(rounders: Dict[str, SoftRound], mode: str) -> None:
    for sr in rounders.values():
        sr.mode = mode


def detach(block: nn.Module, rounders: Dict[str, SoftRound], mode: str = "hard") -> None:
    """Bake the ``mode`` weights into plain parameters and remove the parametrizations."""
    set_mode(rounders, mode)
    mods = dict(block.named_modules())
    with torch.no_grad():
        for n in rounders:
            parametrize.remove_parametrizations(mods[n], "weight", leave_parametrized=True)
            mods[n].weight.requires_grad_(False)


# --------------------------------------------------------------------------- #
# activations

class LSQ(nn.Module):
    """Asymmetric fake quantization with a learned step: the zero point is fixed from the initial range
    [lo, hi], the step is s0 * exp(u) with u learned; rounding is straight-through."""

    def __init__(self, lo: float, hi: float, bits: int = 8):
        super().__init__()
        lo, hi = min(float(lo), 0.0), max(float(hi), 0.0)
        self.levels = float((1 << int(bits)) - 1)
        s0 = max((hi - lo) / self.levels, 1e-8)
        self.register_buffer("s0", torch.tensor(s0))
        self.register_buffer("zero", torch.tensor(float(round(-lo / s0))))
        self.u = nn.Parameter(torch.zeros(()))

    def step(self) -> torch.Tensor:
        return self.s0 * torch.exp(self.u)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = self.step()
        v = x / s + self.zero
        v = v + (torch.round(v) - v).detach()
        return ((torch.clamp(v, 0.0, self.levels) - self.zero) * s).to(x.dtype)

    def range(self) -> Tuple[float, float]:
        s = float(self.step())
        return -float(self.zero) * s, (self.levels - float(self.zero)) * s


class ActHooks:
    """Forward pre-hooks that fake-quantize the first input of ``points`` [(key, module, splits)], where
    ``splits`` is None or the widths of the parts of the last dimension (one LSQ each). ``init`` gives the
    initial (lo, hi) per key and part. ``enabled`` switches all of them."""

    def __init__(self, points, init: Dict[str, List[Tuple[float, float]]], bits: int = 8):
        self.points, self.bits, self.enabled = points, bits, True
        self.q = nn.ModuleDict()
        self.splits = {}
        for key, _m, splits in points:
            self.splits[key] = splits
            self.q[self._k(key)] = nn.ModuleList([LSQ(lo, hi, bits) for lo, hi in init[key]])
        self._handles = []

    @staticmethod
    def _k(key: str) -> str:
        return key.replace(".", "/")

    def parameters(self):
        return self.q.parameters()

    def _hook(self, key):
        def hook(module, inputs):
            if not self.enabled:
                return None
            x, qs, splits = inputs[0], self.q[self._k(key)], self.splits[key]
            if splits is None:
                y = qs[0](x)
            else:
                y = torch.cat([q(p) for q, p in zip(qs, torch.split(x, list(splits), dim=-1))], dim=-1)
            return (y,) + tuple(inputs[1:])
        return hook

    def __enter__(self):
        self._handles = [m.register_forward_pre_hook(self._hook(k)) for k, m, _s in self.points]
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        self._handles = []

    def ranges(self) -> Dict[str, dict]:
        """Learned ranges per key: {"min", "max"} of the whole input, plus "parts" [{width, min, max}]."""
        out = {}
        for key, _m, splits in self.points:
            rs = [q.range() for q in self.q[self._k(key)]]
            d = {"min": min(r[0] for r in rs), "max": max(r[1] for r in rs)}
            if splits is not None:
                d["parts"] = [{"width": int(w), "min": r[0], "max": r[1]} for w, r in zip(splits, rs)]
            out[key] = d
        return out


@torch.no_grad()
def input_ranges(points, run_batches: Callable[[], None], q: Tuple[float, float] = (1e-4, 1 - 1e-4),
                 subsample: int = 200_000) -> Dict[str, List[Tuple[float, float]]]:
    """Initial (lo, hi) per key and part: the 0.01 / 99.99 percentiles of each call's input (subsampled),
    enveloped over calls, as ``haarq.act_quant``'s ``pct`` mode. ``run_batches`` runs the calibration data."""
    acc: Dict[str, List[List[float]]] = {}

    def hook_of(key, splits):
        def hook(module, inputs):
            x = inputs[0].detach().float()
            parts = [x] if splits is None else torch.split(x, list(splits), dim=-1)
            cur = acc.setdefault(key, [[math.inf, -math.inf] for _ in parts])
            for i, p in enumerate(parts):
                f = p.reshape(-1)
                if f.numel() > subsample:
                    f = f[torch.randint(f.numel(), (subsample,), device=f.device)]
                lo, hi = torch.quantile(f, torch.tensor(q, device=f.device)).tolist()
                cur[i][0], cur[i][1] = min(cur[i][0], lo), max(cur[i][1], hi)
        return hook

    hs = [m.register_forward_pre_hook(hook_of(k, s)) for k, m, s in points]
    try:
        run_batches()
    finally:
        for h in hs:
            h.remove()
    return {k: [(lo, hi) for lo, hi in v] for k, v in acc.items()}


# --------------------------------------------------------------------------- #
# reconstruction loops

def masked_mse(out: torch.Tensor, target: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
    """Squared error summed over the last dim, averaged over valid positions (``mask`` True = valid)."""
    e = ((out.float() - target.float()) ** 2).sum(dim=-1)
    if mask is None:
        return e.mean()
    m = mask.to(e.dtype)
    return (e * m).sum() / m.sum().clamp(min=1)


class BlockData:
    """Calibration data of one block: a list of calls, each (inputs tuple, FP target, valid mask), all with
    the same leading batch dimension within a call. ``batch(rng, n)`` draws ``n`` rows of one random call."""

    def __init__(self, calls: Sequence[Tuple[tuple, torch.Tensor, Optional[torch.Tensor]]]):
        self.calls = list(calls)

    def __len__(self):
        return len(self.calls)

    def batch(self, gen: torch.Generator, n: int):
        inp, tgt, mask = self.calls[int(torch.randint(len(self.calls), (1,), generator=gen))]
        rows = tgt.shape[0]
        idx = torch.randperm(rows, generator=gen)[:min(n, rows)].to(tgt.device)
        pick = lambda t: t.index_select(0, idx) if torch.is_tensor(t) and t.dim() > 0 and t.shape[0] == rows else t
        return tuple(pick(t) for t in inp), tgt.index_select(0, idx), (None if mask is None else mask.index_select(0, idx))


@torch.no_grad()
def block_loss(block: nn.Module, run: Callable, data: BlockData, max_calls: int = 0) -> float:
    """Mean masked MSE over the calls of ``data`` (the first ``max_calls`` if given)."""
    calls = data.calls[:max_calls] if max_calls else data.calls
    tot = 0.0
    for inp, tgt, mask in calls:
        tot += float(masked_mse(run(block, inp), tgt, mask))
    return tot / max(len(calls), 1)


def reconstruct(block: nn.Module, rounders: Dict[str, SoftRound], run: Callable, data: BlockData, *,
                iters: int = 10_000, batch: int = 32, lr: float = 1e-2, reg: float = 100.0, warmup: float = 0.2,
                beta=(20.0, 2.0), seed: int = 0, eval_calls: int = 8, log: Optional[Callable[[str], None]] = None,
                time_only: bool = False) -> dict:
    """Learn the rounding of every layer in ``block`` jointly: loss = block-output MSE relative to nearest
    rounding + ``reg`` x mean rounding regulariser (reg 100 as the layer-wise AdaRound; chosen on the synthetic
    blocks of tests/test_brecq.py, where weaker values left the rounding soft and hard rounding near nearest) (after the warm-up, exponent annealed from beta[0] to
    beta[1]). Ends in hard rounding, or nearest if that has the lower loss on the first ``eval_calls``
    calls. ``time_only`` runs the loop and returns its timing without the final comparison."""
    params = [sr.alpha for sr in rounders.values()]
    n_round = sum(p.numel() for p in params)
    opt = torch.optim.Adam(params, lr=lr)
    gen = torch.Generator().manual_seed(seed)
    set_mode(rounders, "nearest")
    e_near = block_loss(block, run, data, eval_calls)
    norm = max(e_near, 1e-30)
    set_mode(rounders, "soft")
    sync = torch.cuda.synchronize if any(p.is_cuda for p in params) else (lambda: None)
    sync()
    t0 = time.perf_counter()
    for it in range(iters):
        inp, tgt, mask = data.batch(gen, batch)
        loss = masked_mse(run(block, inp), tgt, mask) / norm
        if it >= warmup * iters:
            done = (it - warmup * iters) / max((1 - warmup) * iters, 1)
            b = beta[1] + (beta[0] - beta[1]) * 0.5 * (1 + math.cos(math.pi * done))
            loss = loss + reg * sum(sr.round_loss(b) for sr in rounders.values()) / n_round
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if log and (it + 1) % max(iters // 5, 1) == 0:
            log(f"    iter {it + 1}/{iters}: loss {float(loss):.4f}")
    sync()
    ms = (time.perf_counter() - t0) * 1000 / max(iters, 1)
    res = {"iters": iters, "ms_per_iter": ms, "loss_nearest": e_near, "n_round": n_round}
    if time_only:
        return res
    set_mode(rounders, "hard")
    e_hard = block_loss(block, run, data, eval_calls)
    res.update(loss_hard=e_hard, chosen="hard" if e_hard <= e_near else "nearest",
               flipped=float(sum(((sr.h() >= 0.5).float() + sr.floor != sr.nearest_q).sum() for sr in rounders.values())) / n_round)
    set_mode(rounders, res["chosen"])
    return res


def reconstruct_act(block: nn.Module, hooks: ActHooks, run: Callable, data: BlockData, *, iters: int = 2_000,
                    batch: int = 32, lr: float = 1e-3, seed: int = 0, eval_calls: int = 8,
                    log: Optional[Callable[[str], None]] = None) -> dict:
    """Learn the activation steps of ``hooks`` (installed on ``block``) with the weights fixed, on the same
    block-output loss. Keeps the initial steps if learning does not lower the loss."""
    params = list(hooks.parameters())
    opt = torch.optim.Adam(params, lr=lr)
    gen = torch.Generator().manual_seed(seed)
    e0 = block_loss(block, run, data, eval_calls)
    start = [p.detach().clone() for p in params]
    sync = torch.cuda.synchronize if params and params[0].is_cuda else (lambda: None)
    sync()
    t0 = time.perf_counter()
    for it in range(iters):
        inp, tgt, mask = data.batch(gen, batch)
        loss = masked_mse(run(block, inp), tgt, mask) / max(e0, 1e-30)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if log and (it + 1) % max(iters // 5, 1) == 0:
            log(f"    act iter {it + 1}/{iters}: loss {float(loss):.4f}")
    sync()
    ms = (time.perf_counter() - t0) * 1000 / max(iters, 1)
    e1 = block_loss(block, run, data, eval_calls)
    if e1 > e0:
        with torch.no_grad():
            for p, s in zip(params, start):
                p.copy_(s)
    return {"iters": iters, "ms_per_iter": ms, "loss_init": e0, "loss_learned": e1, "kept": "learned" if e1 <= e0 else "init"}


@contextmanager
def frozen(module: nn.Module):
    """requires_grad off for every parameter of ``module`` (restored afterwards)."""
    state = [(p, p.requires_grad) for p in module.parameters()]
    for p, _ in state:
        p.requires_grad_(False)
    try:
        yield
    finally:
        for p, r in state:
            p.requires_grad_(r)
