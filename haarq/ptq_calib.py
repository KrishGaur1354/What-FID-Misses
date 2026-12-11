"""Collect layer-input statistics for the calibrated quantizers (GPTQ, AWQ).

``StatsCollector`` hooks every ``nn.Linear`` and ``nn.Conv1d`` under a module and
accumulates, per layer, the second moment ``H = E[x x^T]`` and ``E|x|`` of the rows the
weight multiplies. For a convolution a "row" is one receptive field, flattened in the
order of ``weight.reshape(out, -1)`` (input channel first, then kernel tap); a grouped
convolution gets one set of statistics per group. See ``haarq.ptq`` for how they are used.

Mamba's ``dt_proj`` is never called as a module (its weight is applied directly), so
its input is taken from the output of the sibling ``x_proj``: the first ``dt_rank``
columns. Mamba's fused fast path bypasses the modules altogether; ``slow_path`` switches
it off while calibrating.

With ``padding=haarq.padding_rows.PaddingRows(...)`` the rows whose outputs are discarded
(padded frames of the frame layers, padded patches of the Mamba blocks; see that module)
are left out of the statistics.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .padding_rows import PaddingRows
from .ptq import LayerStats


def conv1d_rows(x: torch.Tensor, conv: nn.Conv1d, limit: int = None) -> torch.Tensor:
    """Receptive fields of ``conv`` over ``x`` (B, C, L) as (G, B * L_out, C / G * k).

    ``limit`` keeps only the first ``limit`` output positions, for a causal convolution
    whose output is truncated to the input length (Mamba's ``conv1d(x)[..., :L]``).
    """
    if conv.dilation != (1,):
        raise NotImplementedError("dilated convolutions are not handled")
    if conv.padding_mode != "zeros" or isinstance(conv.padding, str):
        raise NotImplementedError("only explicit zero padding is handled")
    k, G, pad = conv.kernel_size[0], conv.groups, conv.padding[0]
    u = F.pad(x, (pad, pad)).unfold(2, k, conv.stride[0])              # (B, C, L_out, k)
    if limit is not None:
        u = u[:, :, :limit]
    B, C, L, _ = u.shape
    u = u.reshape(B, G, C // G, L, k).permute(1, 0, 3, 2, 4)            # (G, B, L_out, C/G, k)
    return u.reshape(G, B * L, (C // G) * k)


class _Acc:
    def __init__(self):
        self.H = None
        self.abs = None
        self.n = 0

    def add(self, rows: torch.Tensor) -> None:
        """rows: (G, N, d)"""
        r = rows.detach().double()
        H = torch.einsum("gni,gnj->gij", r, r)
        a = r.abs().sum(dim=1)
        if self.H is None:
            self.H, self.abs = H, a
        else:
            self.H += H
            self.abs += a
        self.n += r.shape[1]

    def stats(self) -> LayerStats:
        return LayerStats((self.H / self.n).cpu(), (self.abs / self.n).cpu(), self.n)


class StatsCollector:
    """Use as a context manager around the forward passes to calibrate on.

    ``prefix`` is prepended to the module names so that the keys match the state_dict
    (``prefix + name + ".weight"``). ``padding`` (same prefix) drops discarded padded rows.
    """

    def __init__(self, root: nn.Module, prefix: str = "", padding: Optional[PaddingRows] = None):
        self.root, self.prefix, self.padding = root, prefix, padding
        self.acc: Dict[str, _Acc] = {}
        self.derived: Dict[str, _Acc] = {}       # Mamba in_proj / conv1d, from the block input
        self._handles = []

    def _key(self, name: str) -> str:
        return f"{self.prefix}{name}.weight"

    def __enter__(self):
        if self.padding is not None:
            self.padding.__enter__()
        modules = dict(self.root.named_modules())
        for name, m in modules.items():
            if isinstance(m, nn.Linear):
                self._handles.append(m.register_forward_hook(self._linear_hook(self._key(name))))
            elif isinstance(m, nn.Conv1d):
                self._handles.append(m.register_forward_hook(self._conv_hook(self._key(name))))
            # Mamba applies in_proj.weight by matmul and hands conv1d.weight to a CUDA
            # kernel, so neither module is ever called: rebuild their inputs from the
            # block's own input
            if (isinstance(getattr(m, "in_proj", None), nn.Linear)
                    and isinstance(getattr(m, "conv1d", None), nn.Conv1d)
                    and hasattr(m, "x_proj") and hasattr(m, "dt_proj")):
                sub = f"{name}." if name else ""
                self._handles.append(m.register_forward_pre_hook(
                    self._mamba_hook(self._key(sub + "in_proj"), self._key(sub + "conv1d"))))
            # Mamba: dt_proj's input is the first dt_rank columns of x_proj's output
            if name.endswith("x_proj") and isinstance(m, nn.Linear):
                parent = modules.get(name.rsplit(".", 1)[0] if "." in name else "")
                dt = getattr(parent, "dt_proj", None)
                if isinstance(dt, nn.Linear):
                    key = self._key(name[:-len("x_proj")] + "dt_proj")
                    self._handles.append(m.register_forward_hook(self._dt_hook(key, dt.in_features)))
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        self._handles = []
        if self.padding is not None:
            self.padding.__exit__(*exc)

    def _add(self, store: Dict[str, _Acc], key: str, rows: torch.Tensor) -> None:
        """rows (G, N, d) in (batch, position) order; padded rows dropped if masking."""
        if self.padding is not None:
            keep = self.padding.keep(key, rows.shape[1])
            if keep is not None:
                rows = rows[:, keep]
        store.setdefault(key, _Acc()).add(rows)

    def _linear_hook(self, key):
        def hook(module, inputs, output):
            x = inputs[0]
            self._add(self.acc, key, x.reshape(1, -1, x.shape[-1]))
        return hook

    def _conv_hook(self, key):
        def hook(module, inputs, output):
            limit = None
            if self.padding is not None and self.padding.kinds.get(key) == "mamba_in":
                limit = inputs[0].shape[-1]            # a called Mamba conv1d: Mamba cuts to L
            self._add(self.acc, key, conv1d_rows(inputs[0], module, limit=limit))
        return hook

    def _dt_hook(self, key, dt_rank):
        def hook(module, inputs, output):
            # a directly-called dt_proj module would be counted by its own hook as well;
            # Mamba never calls it, so this is the only source
            self._add(self.acc, key, output.reshape(1, -1, output.shape[-1])[..., :dt_rank])
        return hook

    def _mamba_hook(self, key_in, key_conv):
        def hook(module, inputs):
            h = inputs[0]                                             # (B, L, D)
            if h.dim() != 3:
                return
            self._add(self.derived, key_in, h.reshape(1, -1, h.shape[-1]))
            xz = F.linear(h, module.in_proj.weight, module.in_proj.bias)
            c = module.conv1d.in_channels                             # xz = (x, z); x feeds the conv
            if xz.shape[-1] >= c:
                x = xz[..., :c].transpose(1, 2)
                self._add(self.derived, key_conv,
                          conv1d_rows(x, module.conv1d, limit=h.shape[1]))  # output is cut to L
        return hook

    def result(self) -> Dict[str, LayerStats]:
        """Statistics per state_dict key. A layer's own hook wins; the Mamba-derived
        statistics are used only for layers that were never called as modules."""
        out = {k: a.stats() for k, a in self.acc.items() if a.n > 0}
        for k, a in self.derived.items():
            if k not in out and a.n > 0:
                out[k] = a.stats()
        return out


@contextmanager
def slow_path(root: nn.Module):
    """Temporarily turn off Mamba's fused fast path so its layers run as modules."""
    changed = [m for m in root.modules() if getattr(m, "use_fast_path", False) is True]
    for m in changed:
        m.use_fast_path = False
    try:
        yield len(changed)
    finally:
        for m in changed:
            m.use_fast_path = True


def save_stats(path, stats: Dict[str, LayerStats], meta: dict) -> None:
    torch.save({"meta": meta,
                "layers": {k: {"H": s.H, "mean_abs": s.mean_abs, "n": s.n} for k, s in stats.items()}},
               path)


def load_stats(path):
    """-> (stats by state_dict key, meta)"""
    blob = torch.load(path, map_location="cpu", weights_only=False)
    return ({k: LayerStats(v["H"], v["mean_abs"], int(v["n"])) for k, v in blob["layers"].items()},
            blob.get("meta", {}))
