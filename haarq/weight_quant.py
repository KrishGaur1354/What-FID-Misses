"""Real *weight/activation* quantization of a PyTorch generator — the C2 linchpin.

Everything else in ``haarq`` quantizes the *motion signal* (the decoded
``(T,22,3)`` tensor). That is a proxy. The paper's headline — "post-training
quantization of a text-to-motion **generator** preserves FID while breaking
biomechanics" — is a claim about the **network's weights**, not its output. This
module is the missing piece: it takes any ``torch.nn.Module`` generator and
returns a genuinely weight-quantized copy, so the pipeline

    quantize(network) -> generate(caption) -> score(biomech + FID)

is exercised on the real object the thesis is about.

Four schemes, all runnable on a CPU-only laptop (the T1 cloud path swaps in the
real Light-T2M module unchanged):

  * ``FP32``          — the untouched baseline.
  * ``INT8_DYNAMIC``  — ``torch.ao.quantization.quantize_dynamic`` on all
                        ``nn.Linear`` layers: real dynamic-range INT8 kernels
                        (activations quantized per-batch at runtime, weights INT8).
  * ``INT8_WEIGHT``   — weight-only INT8: every Linear/Conv weight is replaced by
                        its per-output-channel symmetric quantize→dequantize.
  * ``INT4_WEIGHT``   — the same, at 4 bits — the aggressive edge setting where
                        the biomechanical damage is largest.

Weight-only fake-quant is numerically identical to storing INT weights and
dequantizing them at load time (what AWQ/GPTQ deployment does); doing it in-place
keeps the forward pass hardware-independent so the *effect* — the point of the
paper — reproduces on any machine. See ``docs``/§16 of the implementation plan.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn


class WeightQuantScheme(str, Enum):
    """Post-training quantization schemes applied to a generator network."""

    FP32 = "FP32"
    INT8_DYNAMIC = "INT8-dyn"
    INT8_WEIGHT = "INT8-weight"
    # intermediate weight-only widths for the metric-sensitivity crossover sweep (#1)
    INT7_WEIGHT = "INT7-weight"
    INT6_WEIGHT = "INT6-weight"
    INT5_WEIGHT = "INT5-weight"
    INT4_WEIGHT = "INT4-weight"

    @property
    def weight_bits(self) -> int:
        """Nominal bits used to store each quantizable weight."""
        return {"FP32": 32, "INT8-dyn": 8, "INT8-weight": 8, "INT7-weight": 7,
                "INT6-weight": 6, "INT5-weight": 5, "INT4-weight": 4}[self.value]

    @property
    def is_weight_only(self) -> bool:
        """True for the in-place fake-quant schemes (not the torch.ao dynamic one)."""
        return self in (WeightQuantScheme.INT8_WEIGHT, WeightQuantScheme.INT7_WEIGHT,
                        WeightQuantScheme.INT6_WEIGHT, WeightQuantScheme.INT5_WEIGHT,
                        WeightQuantScheme.INT4_WEIGHT)


# Module types whose weights we quantize. Everything else (norms, embeddings kept
# high-precision by convention, activations) stays FP32 — matching the standard
# "quantize the matmul-heavy layers, leave the rest" PTQ recipe (plan §11 risk row).
_QUANTIZABLE = (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d)


# --------------------------------------------------------------------------- #
# core fake-quant primitive
# --------------------------------------------------------------------------- #
def fake_quantize_tensor(w: torch.Tensor, bits: int, per_channel_dim: int = 0) -> torch.Tensor:
    """Symmetric per-channel quantize→dequantize of a weight tensor.

    Uses signed ``bits``-bit levels (``[-(2^{b-1}-1), 2^{b-1}-1]``) with a
    per-output-channel scale = max|w| / qmax. This is the exact numeric effect of
    storing ``w`` as ``bits``-bit integers with a per-channel scale and expanding
    it back to float at inference — i.e. weight-only PTQ.

    Parameters
    ----------
    w:               the weight tensor.
    bits:            bit-width (2..8 meaningful; 8 and 4 are what the paper uses).
    per_channel_dim: axis treated as the output-channel axis for the scale.
    """
    bits = int(bits)
    if bits >= 32:
        return w
    qmax = float((1 << (bits - 1)) - 1)  # e.g. 127 for INT8, 7 for INT4
    if qmax < 1:
        qmax = 1.0

    # reshape so the channel axis is first, flatten the rest
    w_moved = w.transpose(0, per_channel_dim) if per_channel_dim != 0 else w
    flat = w_moved.reshape(w_moved.shape[0], -1)
    scale = flat.abs().amax(dim=1) / qmax           # (C,)
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    q = torch.clamp(torch.round(flat / scale[:, None]), -qmax, qmax)
    deq = (q * scale[:, None]).reshape(w_moved.shape)
    return deq.transpose(0, per_channel_dim) if per_channel_dim != 0 else deq


def _quantize_module_weights_(module: nn.Module, bits: int) -> int:
    """In-place weight-only fake-quant of every quantizable child. Returns the
    number of layers touched."""
    touched = 0
    for m in module.modules():
        if isinstance(m, _QUANTIZABLE) and hasattr(m, "weight") and m.weight is not None:
            with torch.no_grad():
                m.weight.data = fake_quantize_tensor(m.weight.data, bits, per_channel_dim=0)
            touched += 1
    return touched


# --------------------------------------------------------------------------- #
# size accounting
# --------------------------------------------------------------------------- #
def _bytes_per_weight(bits: int) -> float:
    return bits / 8.0


def model_size_bytes(module: nn.Module, scheme: WeightQuantScheme) -> Tuple[float, float]:
    """Return ``(quantized_bytes, fp32_bytes)`` for the parameter payload.

    Quantizable-layer weights are counted at the scheme's bit-width (plus a small
    per-channel scale overhead); every other parameter stays FP32. This is the
    real on-disk model-size compression the efficiency axis reports — not a
    signal bit-rate.
    """
    wbits = scheme.weight_bits
    q_bytes = 0.0
    fp32_bytes = 0.0
    quant_ids = set()
    for m in module.modules():
        if isinstance(m, _QUANTIZABLE) and m.weight is not None:
            n = m.weight.numel()
            q_bytes += n * _bytes_per_weight(wbits)
            # per-output-channel scale (FP16) when quantized
            if wbits < 32:
                q_bytes += m.weight.shape[0] * 2
            fp32_bytes += n * 4.0
            quant_ids.add(id(m.weight))
            if m.bias is not None:
                q_bytes += m.bias.numel() * 4.0
                fp32_bytes += m.bias.numel() * 4.0
                quant_ids.add(id(m.bias))
    # all remaining params counted at FP32 in both totals
    for p in module.parameters():
        if id(p) not in quant_ids:
            q_bytes += p.numel() * 4.0
            fp32_bytes += p.numel() * 4.0
    return q_bytes, fp32_bytes


# --------------------------------------------------------------------------- #
# public API
# --------------------------------------------------------------------------- #
@dataclass
class WeightQuantInfo:
    """What ``apply_weight_quant`` did, for the leaderboard / UI."""

    scheme: WeightQuantScheme
    layers_quantized: int
    model_bytes: float
    fp32_bytes: float
    param_count: int

    @property
    def compression(self) -> float:
        return self.fp32_bytes / self.model_bytes if self.model_bytes > 0 else 1.0

    @property
    def model_kb(self) -> float:
        return self.model_bytes / 1024.0


def apply_weight_quant(model: nn.Module,
                       scheme: WeightQuantScheme) -> Tuple[nn.Module, WeightQuantInfo]:
    """Return ``(quantized_model, info)`` — a genuinely weight-quantized copy.

    The input ``model`` is never mutated; a deep copy is quantized and returned so
    the FP32 baseline stays intact for paired comparisons. Works on CPU for every
    scheme, so the whole C2 sweep runs without a GPU (the real generator swaps in
    unchanged for the cloud run).
    """
    param_count = sum(p.numel() for p in model.parameters())

    if scheme is WeightQuantScheme.FP32:
        qmodel = copy.deepcopy(model).eval()
        layers = 0
    elif scheme is WeightQuantScheme.INT8_DYNAMIC:
        # real torch.ao dynamic INT8 on Linear layers (CPU fbgemm/qnnpack kernels)
        base = copy.deepcopy(model).eval()
        qmodel = torch.ao.quantization.quantize_dynamic(
            base, {nn.Linear}, dtype=torch.qint8)
        layers = sum(1 for m in model.modules() if isinstance(m, nn.Linear))
    else:  # INT8_WEIGHT / INT4_WEIGHT
        qmodel = copy.deepcopy(model).eval()
        layers = _quantize_module_weights_(qmodel, scheme.weight_bits)

    q_bytes, fp32_bytes = model_size_bytes(model, scheme)
    info = WeightQuantInfo(
        scheme=scheme, layers_quantized=layers,
        model_bytes=q_bytes, fp32_bytes=fp32_bytes, param_count=param_count,
    )
    return qmodel, info


# BitWidth (studio enum) name -> scheme, so the GUI's 4 presets map to real PTQ.
def scheme_for_bitwidth(name: str) -> WeightQuantScheme:
    """Map a studio ``BitWidth`` value ("FP32"/"INT8"/"INT4"/"BioQuant") to a
    weight-quant scheme. BioQuant uses INT4 weights + a bone-projection recovery
    applied to the *generated* motion (handled by the caller)."""
    return {
        "FP32": WeightQuantScheme.FP32,
        "INT8": WeightQuantScheme.INT8_WEIGHT,
        "INT4": WeightQuantScheme.INT4_WEIGHT,
        "BioQuant": WeightQuantScheme.INT4_WEIGHT,
    }.get(name, WeightQuantScheme.FP32)
