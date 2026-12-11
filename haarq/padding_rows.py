"""Which calibration rows of a Light-T2M layer can reach a valid output (padding mask).

A calibration batch is padded to its longest clip. Light-T2M zeroes padded frames at the
start of every module and the sampler zeroes them after every step, but inside a module
padded positions are still computed, and some of them feed valid outputs:

* ``LocalModule``'s GroupNorm takes its statistics over every position, padded ones
  included, so its convolutions' padded rows count.
* ``MixedModule`` runs Mamba over ``[patches flipped, patches]`` and keeps the second
  half. The scan state crosses from the first half into the second, so every first-half
  position counts, padded patches included. In the second half the padded patches come
  last and the scan is causal, so they reach only padded outputs.

A row is dropped only where its output is provably discarded:

  ``frame``      m_input_proj, final_fc, m_output_proj: rows at padded frames (their outputs
                 are zeroed by the next module or by the sampler)
  ``mamba_in``   a Mamba block's in_proj, conv1d, x_proj, dt_proj: second-half rows at
                 padded patches (a patch counts as valid if any of its frames is)
  ``mamba_out``  a Mamba block's out_proj: every first-half row (that half of the output is
                 thrown away) and second-half rows at padded patches

Every other layer keeps all rows. Rows are in (batch, position) order, as the collectors
flatten them. ``PaddingRows`` reads the frame mask of each denoiser call from the
denoiser's arguments, ``denoiser(motion, mask, timestep, text)``, through a pre-hook that
the collectors install while they are active.
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn

FRAME_LAYERS = ("m_input_proj", "final_fc", "m_output_proj")
MAMBA_IN = ("in_proj", "conv1d", "x_proj", "dt_proj")


def _is_mamba(m: nn.Module) -> bool:
    return all(isinstance(getattr(m, a, None), nn.Module)
               for a in ("in_proj", "conv1d", "x_proj", "dt_proj", "out_proj"))


class PaddingRows:
    """Row masks for the calibration collectors (``StatsCollector``, ``ActCalibrator``).

    ``prefix`` must match the collector's, so that keys are ``prefix + name + ".weight"``.
    """

    def __init__(self, root: nn.Module, prefix: str = "", patch_size: int = 8,
                 frame_layers=FRAME_LAYERS, mask_arg: int = 1):
        self.root, self.patch, self.mask_arg = root, int(patch_size), mask_arg
        self.lengths: Optional[torch.Tensor] = None
        self.kinds: Dict[str, str] = {}
        for name, m in root.named_modules():
            sub = f"{name}." if name else ""
            if name.rsplit(".", 1)[-1] in frame_layers and isinstance(m, (nn.Linear, nn.Conv1d)):
                self.kinds[f"{prefix}{name}.weight"] = "frame"
            if _is_mamba(m):
                for c in MAMBA_IN:
                    self.kinds[f"{prefix}{sub}{c}.weight"] = "mamba_in"
                self.kinds[f"{prefix}{sub}out_proj.weight"] = "mamba_out"
        self._handle = None
        self._users = 0
        self.kept = {}                                  # key -> [rows kept, rows seen]

    def __enter__(self):
        if self._users == 0:
            self._handle = self.root.register_forward_pre_hook(self._read_mask)
        self._users += 1
        return self

    def __exit__(self, *exc):
        self._users -= 1
        if self._users == 0 and self._handle is not None:
            self._handle.remove()
            self._handle = None

    def _read_mask(self, module, args):
        mask = args[self.mask_arg]
        if mask.dim() != 2 or mask.dtype != torch.bool:
            raise ValueError(f"denoiser argument {self.mask_arg} is not a (batch, frames) bool mask")
        self.lengths = mask.sum(1)

    def keep(self, key: str, n_rows: int) -> Optional[torch.Tensor]:
        """Bool mask over the ``n_rows`` rows of layer ``key`` in this call, or None (keep all)."""
        kind = self.kinds.get(key)
        if kind is None:
            return None
        if self.lengths is None:
            raise RuntimeError("no frame mask seen yet: the denoiser pre-hook did not run")
        n = self.lengths
        B = n.shape[0]
        if n_rows % B:
            raise ValueError(f"{key}: {n_rows} rows do not split over a batch of {B}")
        L = n_rows // B
        pos = torch.arange(L, device=n.device)[None]
        if kind == "frame":
            if L < int(n.max()):
                raise ValueError(f"{key}: {L} positions, fewer than the longest clip ({int(n.max())})")
            k = pos < n[:, None]
        else:
            if L % 2:
                raise ValueError(f"{key}: odd length {L} for a [flipped, forward] Mamba sequence")
            P = L // 2
            valid = (n + self.patch - 1) // self.patch               # patches with a valid frame
            fwd_valid = (pos >= P) & (pos - P < valid[:, None])
            k = (pos < P) | fwd_valid if kind == "mamba_in" else fwd_valid
        k = k.reshape(-1)
        acc = self.kept.setdefault(key, [0, 0])
        acc[0] += int(k.sum())
        acc[1] += n_rows
        return k

    def summary(self) -> Dict[str, float]:
        """Share of rows kept per masked layer over everything seen."""
        return {k: a[0] / a[1] for k, a in self.kept.items() if a[1]}
