"""Hadamard rotation of a layer input before 8-bit quantization, simulated (the idea of Quamba, Chiang et al. 2025, for the
input of Mamba's output projection, where activation outliers concentrate). For a linear layer y = x W^T and an orthonormal
H, y = (x H)(W H)^T, so x H can be quantized instead of x: the rotation spreads an outlier channel over all channels.
Simulated here as x -> Q(x H) H^T fed to the unchanged layer; only the activations see the rotation (weights are as
stored), and no fused kernel is implied.
"""
from __future__ import annotations

from functools import lru_cache

import torch


@lru_cache(maxsize=8)
def _sylvester(n: int) -> torch.Tensor:
    if n < 1 or n & (n - 1):
        raise ValueError(f"Hadamard size must be a power of two, got {n}")
    h = torch.ones(1, 1, dtype=torch.float64)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / n ** 0.5


def hadamard(n: int, device=None, dtype=torch.float32) -> torch.Tensor:
    """Normalised (orthonormal, symmetric) n x n Sylvester-Hadamard matrix."""
    return _sylvester(n).to(device=device, dtype=dtype)


def rotate(x: torch.Tensor) -> torch.Tensor:
    """x @ H over the last dimension."""
    return x @ hadamard(x.shape[-1], x.device, x.dtype)
