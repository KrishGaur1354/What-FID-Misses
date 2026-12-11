"""Post-training weight quantizers for Linear / Conv1d weights (Phase B1).

Minimal re-implementations, written for this model rather than pulled from an
LLM-specific library. Every function takes a weight tensor ``w`` of shape
``(out, in)`` or ``(out, in / groups, k)`` and returns the *dequantized* weight (same
shape, float), so the result can be baked into a checkpoint and scored by the
unmodified Light-T2M evaluator, as ``tools/quantize_ckpt.py`` does.

    maxabs    per-output-channel symmetric scale = max|w| / qmax (the baseline so far)
    mse_clip  per-output-channel scale chosen on a grid to minimise the weight MSE
    group     one max-abs scale per group of ``g`` consecutive weights inside a row
    gptq      GPTQ / OBQ: quantize column by column and push each column's rounding
              error onto the not-yet-quantized columns through the inverse Hessian of
              the layer inputs (Frantar et al., 2023)
    awq       activation-aware scaling (Lin et al., 2024): Q(W * s) / s with a
              per-input-channel scale s = mean|x|^alpha, alpha searched on the layer
              output error. The scale is *simulated*: it is not folded into the
              previous op, so the stored weights are W * s on a uniform grid plus s.

``gptq`` and ``awq`` need calibration statistics of the layer input x (rows = samples):
``H = E[x x^T]`` and ``mean|x|``, collected by ``tools/calibrate.py`` on the TRAIN split.
For a grouped convolution the statistics are per group: ``H`` is ``(G, d, d)`` and
``mean|x|`` is ``(G, d)`` with ``d = in / groups * k``; row ``o`` of the weight belongs to
group ``o // (out / G)``.

The layer output error used throughout is ``E||(W' - W) x||^2 = tr((W' - W) H (W' - W)^T)``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import torch

METHODS = ("maxabs", "mse_clip", "group", "gptq", "awq", "adaround")
CALIBRATED = ("gptq", "awq", "adaround")


def qmax_of(bits: int) -> float:
    """Largest level of a signed symmetric ``bits``-bit grid (7 for INT4, 3 for INT3)."""
    return float(max((1 << (int(bits) - 1)) - 1, 1))


def _rows(w: torch.Tensor) -> torch.Tensor:
    return w.reshape(w.shape[0], -1)


def _round_to_grid(x: torch.Tensor, scale: torch.Tensor, qmax: float) -> torch.Tensor:
    """Quantize-dequantize ``x`` with a broadcastable ``scale`` (zeros in scale -> 1)."""
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    return torch.clamp(torch.round(x / scale), -qmax, qmax) * scale


# --------------------------------------------------------------------------- #
# data-free methods
# --------------------------------------------------------------------------- #

def quant_maxabs(w: torch.Tensor, bits: int) -> torch.Tensor:
    """Per-output-channel max-abs. Same numbers as ``weight_quant.fake_quantize_tensor``."""
    flat = _rows(w.float())
    qmax = qmax_of(bits)
    scale = flat.abs().amax(dim=1, keepdim=True) / qmax
    return _round_to_grid(flat, scale, qmax).reshape(w.shape)


def mse_scales(flat: torch.Tensor, bits: int, grid: int = 100, lo: float = 0.3) -> torch.Tensor:
    """Per-row scale (R, 1) minimising the weight MSE over clip ratios in [lo, 1]."""
    qmax = qmax_of(bits)
    top = flat.abs().amax(dim=1, keepdim=True)
    best_err = torch.full((flat.shape[0], 1), float("inf"), dtype=flat.dtype, device=flat.device)
    best = top / qmax
    for r in torch.linspace(1.0, lo, grid):
        scale = top * float(r) / qmax
        err = ((_round_to_grid(flat, scale, qmax) - flat) ** 2).sum(dim=1, keepdim=True)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best = torch.where(better, scale, best)
    return best


def quant_mse_clip(w: torch.Tensor, bits: int, grid: int = 100) -> torch.Tensor:
    """Per-output-channel MSE-optimal clipping: large weights saturate so that the many
    small ones get a finer grid. Ratio 1.0 is on the grid, so never worse than max-abs."""
    flat = _rows(w.float())
    return _round_to_grid(flat, mse_scales(flat, bits, grid), qmax_of(bits)).reshape(w.shape)


def n_groups(w: torch.Tensor, group_size: int) -> int:
    """Number of scales the ``group`` method stores for this tensor."""
    per_row = _rows(w).shape[1]
    return w.shape[0] * -(-per_row // max(int(group_size), 1))


def quant_group(w: torch.Tensor, bits: int, group_size: int = 64) -> torch.Tensor:
    """One max-abs scale per ``group_size`` consecutive weights of a row (the GPTQ / AWQ
    "group size" convention). A row shorter than the group is one group, i.e. max-abs."""
    flat = _rows(w.float())
    R, n = flat.shape
    g = max(int(group_size), 1)
    pad = (-n) % g
    padded = torch.nn.functional.pad(flat, (0, pad)).reshape(R, -1, g)
    qmax = qmax_of(bits)
    scale = padded.abs().amax(dim=2, keepdim=True) / qmax
    return _round_to_grid(padded, scale, qmax).reshape(R, -1)[:, :n].reshape(w.shape)


# --------------------------------------------------------------------------- #
# calibrated methods
# --------------------------------------------------------------------------- #

@dataclass
class LayerStats:
    """Input statistics of one layer, from ``tools/calibrate.py``."""

    H: torch.Tensor                       # (G, d, d)  E[x x^T] per group
    mean_abs: torch.Tensor                # (G, d)     E|x| per input column
    n: int = 0                            # samples (rows of x) behind the averages

    def check(self, w: torch.Tensor) -> None:
        G, d = self.H.shape[0], self.H.shape[1]
        R, n = _rows(w).shape
        if n != d or R % G != 0:
            raise ValueError(f"stats (G={G}, d={d}) do not fit a weight of shape {tuple(w.shape)}")


def output_error(w: torch.Tensor, w_q: torch.Tensor, stats: LayerStats) -> float:
    """E||(W_q - W) x||^2 summed over output channels, from the input second moment."""
    dW = _rows(w_q.double() - w.double())
    G = stats.H.shape[0]
    dW = dW.reshape(G, -1, dW.shape[1])                          # (G, R/G, d)
    return float(torch.einsum("gri,gij,grj->", dW, stats.H.double(), dW))


def _gptq_block(W: torch.Tensor, H: torch.Tensor, scale: torch.Tensor, qmax: float,
                damp: float, act_order: bool = True) -> torch.Tensor:
    """GPTQ on one (rows, d) block with a fixed per-row scale (rows, 1)."""
    W = W.clone().double()
    H = H.clone().double()
    d = H.shape[0]
    dead = torch.diag(H) <= 0                                     # inputs that are always 0
    H[dead, dead] = 1.0
    W[:, dead] = 0.0
    H += torch.eye(d, dtype=H.dtype, device=H.device) * damp * torch.diag(H).mean()
    # "act order": quantize the columns with the most input energy first, while there
    # are still many later columns to absorb their rounding error
    perm = torch.argsort(torch.diag(H), descending=True) if act_order else torch.arange(d)
    W, H = W[:, perm], H[perm][:, perm]
    # upper Cholesky factor of H^-1: row i holds how an error in column i is best
    # compensated by the later columns
    L = torch.linalg.cholesky(H)
    U = torch.linalg.cholesky(torch.cholesky_inverse(L), upper=True)
    Q = torch.zeros_like(W)
    s = scale.double()
    for i in range(d):
        q = _round_to_grid(W[:, i:i + 1], s, qmax)
        Q[:, i:i + 1] = q
        err = (W[:, i:i + 1] - q) / U[i, i]
        if i + 1 < d:
            W[:, i + 1:] -= err * U[i:i + 1, i + 1:]
    return Q[:, torch.argsort(perm)]


def quant_gptq(w: torch.Tensor, bits: int, stats: LayerStats, damp: float = 0.01,
               scale: str = "mse", act_order: bool = True) -> torch.Tensor:
    """GPTQ with a per-output-channel scale fixed up front (``mse`` clipping or ``maxabs``)
    and columns visited in order of decreasing input energy (``act_order``).

    ``damp`` is the usual ridge term, a fraction of the mean Hessian diagonal. If the
    Cholesky factorisation still fails the damping is raised tenfold, up to three times.
    """
    stats.check(w)
    flat = _rows(w.float())
    qmax = qmax_of(bits)
    s = mse_scales(flat, bits) if scale == "mse" else flat.abs().amax(dim=1, keepdim=True) / qmax
    G = stats.H.shape[0]
    rows = flat.shape[0] // G
    out = torch.empty_like(flat, dtype=torch.float64)
    for g in range(G):
        sl = slice(g * rows, (g + 1) * rows)
        d = damp
        for attempt in range(4):
            try:
                out[sl] = _gptq_block(flat[sl], stats.H[g], s[sl], qmax, d, act_order)
                break
            except torch.linalg.LinAlgError:
                if attempt == 3:
                    raise
                d *= 10.0
    return out.to(w.dtype).reshape(w.shape)


def _adaround_block(W: torch.Tensor, H: torch.Tensor, scale: torch.Tensor, qmax: float, iters: int,
                    lr: float, reg: float, warmup: float = 0.2, beta=(20.0, 2.0),
                    zeta: float = 1.1, gamma: float = -0.1) -> torch.Tensor:
    """AdaRound (Nagel et al. 2020) on W (G, rows, d) with a fixed per-row scale (G, rows, 1) and input
    moments H (G, d, d): the G groups of a grouped convolution are optimised together.

    Each weight learns whether to round down or up. The rectified sigmoid h starts at the weight's
    fractional part; the loss is the output error E||(W_soft - W) x||^2 = tr(dW H dW^T), computed from
    the input second moment, relative to nearest rounding, plus a term that pushes h to 0 or 1 once
    the warm-up is over, with its exponent annealed from beta[0] to beta[1]. Returns the hard result,
    or nearest rounding if that has the lower output error.
    """
    device = H.device
    W = W.double().to(device)
    H = H.double()
    s = torch.where(scale > 0, scale, torch.ones_like(scale)).double().to(device)
    floor = torch.floor(W / s)
    frac = (W / s - floor).clamp(1e-4, 1 - 1e-4)
    alpha = -torch.log((zeta - gamma) / (frac - gamma) - 1)
    alpha = alpha.float().requires_grad_(True)
    opt = torch.optim.Adam([alpha], lr=lr)
    h_of = lambda a: torch.clamp(torch.sigmoid(a).double() * (zeta - gamma) + gamma, 0, 1)
    err_of = lambda q: ((q - W) @ H * (q - W)).sum()
    nearest = torch.clamp(torch.round(W / s), -qmax, qmax) * s
    e0 = err_of(nearest).clamp(min=1e-30)
    for it in range(iters):
        q = torch.clamp(floor + h_of(alpha), -qmax, qmax) * s
        loss = err_of(q) / e0
        if it >= warmup * iters:
            frac_done = (it - warmup * iters) / max((1 - warmup) * iters, 1)
            b = beta[1] + (beta[0] - beta[1]) * 0.5 * (1 + math.cos(math.pi * frac_done))
            loss = loss + reg * (1 - (2 * h_of(alpha) - 1).abs().pow(b)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        hard = torch.clamp(floor + (h_of(alpha) >= 0.5).double(), -qmax, qmax) * s
        return hard if err_of(hard) < err_of(nearest) else nearest


def quant_adaround(w: torch.Tensor, bits: int, stats: LayerStats, iters: int = 8000, lr: float = 0.01,
                   reg: float = 100.0, device: Optional[str] = None) -> torch.Tensor:
    """Layer-wise learned rounding, the weight step of Q-Diffusion-style calibration: a per-channel
    MSE scale, then AdaRound against the layer's output error over the sampler's own inputs (all steps,
    both guidance branches, as in ``tools/calibrate.py``)."""
    stats.check(w)
    flat = _rows(w.float())
    qmax = qmax_of(bits)
    s = mse_scales(flat, bits)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    G = stats.H.shape[0]
    rows = flat.shape[0] // G
    out = _adaround_block(flat.reshape(G, rows, -1), stats.H.to(device), s.reshape(G, rows, 1), qmax,
                          iters, lr, reg).cpu()
    return out.to(w.dtype).reshape(w.shape)


@dataclass
class AWQInfo:
    alpha: float = 0.0
    clip: float = 1.0
    error: float = float("nan")
    error_maxabs: float = float("nan")
    scales: Optional[torch.Tensor] = field(default=None, repr=False)   # (G, d) input scales


def quant_awq(w: torch.Tensor, bits: int, stats: LayerStats, n_alpha: int = 21,
              clips=(1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.6, 0.5),
              return_info: bool = False):
    """AWQ, simulated: W_q = Q(W * s) / s with s_j = mean|x_j|^alpha, normalised so that
    sqrt(max s * min s) = 1 per group. ``alpha`` in [0, 1] and one clip ratio per layer are
    chosen by grid search on the layer output error. alpha = 0, clip = 1 is plain max-abs
    and is on the grid, so the output error is never above max-abs.

    Grouped (depthwise) convolutions get the clip search only: an input scale per
    (group, tap) would cost as much storage as the weights.
    """
    stats.check(w)
    flat = _rows(w.float())
    qmax = qmax_of(bits)
    G = stats.H.shape[0]
    rows = flat.shape[0] // G
    act = stats.mean_abs.float().clamp_min(1e-8)                              # (G, d)
    act_rows = act.repeat_interleave(rows, dim=0)                             # (R, d)

    def run(alpha: float, clip: float):
        s = act_rows ** alpha
        norm = (s.amax(dim=1, keepdim=True) * s.amin(dim=1, keepdim=True)).sqrt()
        s = s / norm.clamp_min(1e-12)
        ws = flat * s
        scale = ws.abs().amax(dim=1, keepdim=True) * clip / qmax
        return _round_to_grid(ws, scale, qmax) / s, s

    base, _ = run(0.0, 1.0)
    info = AWQInfo(error_maxabs=output_error(flat, base, stats))
    best, best_err, best_alpha = base, info.error_maxabs, 0.0
    for a in (torch.linspace(0.0, 1.0, n_alpha)[1:] if G == 1 else []):
        cand, _ = run(float(a), 1.0)
        e = output_error(flat, cand, stats)
        if e < best_err:
            best, best_err, best_alpha = cand, e, float(a)
    best_clip = 1.0
    for c in clips[1:]:
        cand, _ = run(best_alpha, float(c))
        e = output_error(flat, cand, stats)
        if e < best_err:
            best, best_err, best_clip = cand, e, float(c)
    out = best.to(w.dtype).reshape(w.shape)
    if not return_info:
        return out
    info.alpha, info.clip, info.error = best_alpha, best_clip, best_err
    info.scales = run(best_alpha, best_clip)[1][::rows]
    return out, info


# --------------------------------------------------------------------------- #
# dispatch and size accounting
# --------------------------------------------------------------------------- #

def quantize_weight(w: torch.Tensor, bits: int, method: str = "maxabs", group_size: int = 64,
                    stats: Optional[LayerStats] = None) -> torch.Tensor:
    """Dequantized weight under ``method``. Calibrated methods need ``stats``."""
    if int(bits) >= 32:
        return w
    if method == "maxabs":
        return quant_maxabs(w, bits).to(w.dtype)
    if method == "mse_clip":
        return quant_mse_clip(w, bits).to(w.dtype)
    if method == "group":
        return quant_group(w, bits, group_size).to(w.dtype)
    if method in CALIBRATED:
        if stats is None:
            raise ValueError(f"{method} needs calibration statistics for this layer")
        if method == "adaround":
            return quant_adaround(w, bits, stats)
        return quant_gptq(w, bits, stats) if method == "gptq" else quant_awq(w, bits, stats)
    raise ValueError(f"unknown method {method!r}; choose from {METHODS}")


def side_info_bytes(w: torch.Tensor, method: str, group_size: int = 64,
                    conv_groups: int = 1) -> float:
    """Bytes stored next to the integer weights: FP16 scales (and AWQ's input scales,
    which exist only for ungrouped layers)."""
    R, n = _rows(w).shape
    if method == "group":
        return 2.0 * n_groups(w, group_size)
    if method == "awq" and conv_groups == 1:
        return 2.0 * (R + n)              # row scales + per-input-channel s
    return 2.0 * R


def weight_bytes(w: torch.Tensor, bits: int, method: str, group_size: int = 64,
                 conv_groups: int = 1) -> float:
    return w.numel() * bits / 8.0 + side_info_bytes(w, method, group_size, conv_groups)
