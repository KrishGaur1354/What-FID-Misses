"""Biomechanics-guided mixed-precision weight allocation (portfolio Idea #1).

Every mixed-precision PTQ method allocates bits by *weight* sensitivity (Hessian
trace, MSE). None allocate by **downstream biomechanical violation**. The
real-model result motivates exactly this: uniform INT4 breaks physics (violation
0.054 -> 0.158) while INT8 keeps it flat — so the question is *which layers*, if
kept at INT8, buy back the physics at close to INT4's size.

This module answers it. For each quantizable layer it measures how much a clip's
biomechanical-violation index rises when *only that layer* is dropped to the low
bit-width, then spends the INT8 budget on the layers whose quantization hurts
physics most, INT4 elsewhere — a per-layer bit map driven by Δ(biomech), not MSE.

It is model-agnostic (walks ``nn.Linear``/``Conv`` like ``weight_quant``), so the
allocator developed and validated here on the CPU stand-in generator transfers
unchanged to the real Light-T2M denoiser on the pod. The intended headline row:
*bio-mixed-precision reaches ~INT8 physics at ~INT4 size, dominating uniform INT4
on the physics-vs-size Pareto.*
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

from .biomech import biomech_report
from .weight_quant import _QUANTIZABLE, fake_quantize_tensor, model_size_bytes, WeightQuantScheme


GenerateFn = Callable[[nn.Module], np.ndarray]   # model -> (T,22,3) motion


def _quantizable_layers(model: nn.Module) -> List[Tuple[str, nn.Module]]:
    return [(n, m) for n, m in model.named_modules()
            if isinstance(m, _QUANTIZABLE) and getattr(m, "weight", None) is not None]


def _quantize_one_layer(model: nn.Module, target_name: str, bits: int) -> nn.Module:
    """Deep-copy ``model`` and fake-quantize only the layer named ``target_name``."""
    q = copy.deepcopy(model).eval()
    for n, m in q.named_modules():
        if n == target_name and isinstance(m, _QUANTIZABLE):
            with torch.no_grad():
                m.weight.data = fake_quantize_tensor(m.weight.data, bits, per_channel_dim=0)
    return q


def layer_biomech_sensitivity(model: nn.Module, generate: GenerateFn,
                              low_bits: int = 4, fps: int = 20) -> Dict[str, float]:
    """Per-layer Δ(biomechanical violation) when *only* that layer is dropped to
    ``low_bits``. Higher = more physics-critical → deserves more bits."""
    model = model.eval()
    base_v = float(biomech_report(generate(model), fps=fps)["violation_index"])
    sens: Dict[str, float] = {}
    for name, _ in _quantizable_layers(model):
        q = _quantize_one_layer(model, name, low_bits)
        v = float(biomech_report(generate(q), fps=fps)["violation_index"])
        sens[name] = max(v - base_v, 0.0)
    return sens


def allocate_layer_bits(sensitivity: Dict[str, float], model: nn.Module,
                        avg_bits: float = 5.0, hi: int = 8, lo: int = 4) -> Dict[str, int]:
    """Assign ``hi`` bits to the most physics-sensitive layers and ``lo`` to the
    rest, greedily, until the *weight-count-weighted* average bit-width reaches
    ``avg_bits``. Ties and zero-sensitivity layers get ``lo``."""
    layers = _quantizable_layers(model)
    n_weights = {name: int(m.weight.numel()) for name, m in layers}
    total = sum(n_weights.values()) or 1
    # start everyone at lo, promote the most sensitive to hi while budget allows
    bits = {name: lo for name, _ in layers}
    order = sorted(n_weights, key=lambda k: sensitivity.get(k, 0.0), reverse=True)

    def avg_now() -> float:
        return sum(bits[k] * n_weights[k] for k in bits) / total

    for name in order:
        if sensitivity.get(name, 0.0) <= 0.0:
            continue
        bits[name] = hi
        if avg_now() >= avg_bits:
            break
    return bits


def apply_mixed_precision(model: nn.Module, bit_map: Dict[str, int]) -> nn.Module:
    """Return a copy with each named layer fake-quantized to its assigned bits."""
    q = copy.deepcopy(model).eval()
    for n, m in q.named_modules():
        if n in bit_map and isinstance(m, _QUANTIZABLE):
            with torch.no_grad():
                m.weight.data = fake_quantize_tensor(m.weight.data, bit_map[n], per_channel_dim=0)
    return q


@dataclass
class MixedPrecisionInfo:
    """Result of a biomech-guided allocation."""

    bit_map: Dict[str, int]
    sensitivity: Dict[str, float]
    avg_bits: float
    model_bytes: float
    fp32_bytes: float

    @property
    def compression(self) -> float:
        return self.fp32_bytes / self.model_bytes if self.model_bytes > 0 else 1.0

    @property
    def model_kb(self) -> float:
        return self.model_bytes / 1024.0


def _mixed_model_bytes(model: nn.Module, bit_map: Dict[str, int]) -> Tuple[float, float]:
    """(quantized_bytes, fp32_bytes) with per-layer bit-widths (mirrors
    weight_quant.model_size_bytes but per-layer)."""
    layers = {n: m for n, m in _quantizable_layers(model)}
    q_bytes = 0.0
    fp32_bytes = 0.0
    quant_ids = set()
    for name, m in layers.items():
        b = bit_map.get(name, 32)
        n = m.weight.numel()
        q_bytes += n * (b / 8.0) + (m.weight.shape[0] * 2 if b < 32 else 0)
        fp32_bytes += n * 4.0
        quant_ids.add(id(m.weight))
        if m.bias is not None:
            q_bytes += m.bias.numel() * 4.0
            fp32_bytes += m.bias.numel() * 4.0
            quant_ids.add(id(m.bias))
    for p in model.parameters():
        if id(p) not in quant_ids:
            q_bytes += p.numel() * 4.0
            fp32_bytes += p.numel() * 4.0
    return q_bytes, fp32_bytes


def bio_mixed_precision(model: nn.Module, generate: GenerateFn, avg_bits: float = 5.0,
                        hi: int = 8, lo: int = 4, fps: int = 20
                        ) -> Tuple[nn.Module, MixedPrecisionInfo]:
    """End-to-end: measure per-layer biomech sensitivity, allocate bits, quantize.

    Returns ``(quantized_model, info)``. Compare its (violation, size) point
    against uniform ``lo``-bit and uniform ``hi``-bit to show it dominates the
    physics-vs-size Pareto.
    """
    sens = layer_biomech_sensitivity(model, generate, low_bits=lo, fps=fps)
    bit_map = allocate_layer_bits(sens, model, avg_bits=avg_bits, hi=hi, lo=lo)
    qmodel = apply_mixed_precision(model, bit_map)
    n_weights = {name: int(m.weight.numel()) for name, m in _quantizable_layers(model)}
    total = sum(n_weights.values()) or 1
    avg = sum(bit_map[k] * n_weights[k] for k in bit_map) / total
    q_bytes, fp32_bytes = _mixed_model_bytes(model, bit_map)
    info = MixedPrecisionInfo(bit_map=bit_map, sensitivity=sens, avg_bits=float(avg),
                              model_bytes=q_bytes, fp32_bytes=fp32_bytes)
    return qmodel, info
