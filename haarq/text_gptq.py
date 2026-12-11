"""GPTQ for the CLIP text encoder of Light-T2M (CLIP stage 2, the authors' research log 2026-10-14n).

Sequential, layer by layer, the standard GPTQ recipe: the input statistics of each weight
are collected with every earlier weight already quantized. Calibration uses TRAIN captions
only (plus the empty caption, which the unconditional branch encodes). Only token positions
up to and including the end-of-text token count, since the encoder's output is the
end-of-text feature and attention is causal: later positions never reach it.

Weights: attention in/out projections, MLP c_fc / c_proj and the text projection by GPTQ
(``haarq.ptq.quant_gptq``, per-output-channel scale); the token embedding is a lookup table
with no input statistics, so it is rounded per token (RTN) at ``emb_bits``.
"""
from __future__ import annotations

import math
from typing import List

import torch
import torch.nn.functional as F

from haarq.ptq import LayerStats, _round_to_grid, mse_scales, qmax_of, quant_gptq
from haarq.weight_quant import fake_quantize_tensor


def _second_moment(x: torch.Tensor) -> LayerStats:
    x = x.double()
    return LayerStats(H=(x.T @ x / x.shape[0]).unsqueeze(0), mean_abs=x.abs().mean(0).unsqueeze(0), n=x.shape[0])


def gptq_grouped(W: torch.Tensor, H: torch.Tensor, bits: int, group: int, damp: float = 0.01) -> torch.Tensor:
    """GPTQ with one scale per (output channel, group of ``group`` input columns), the scale of a
    group chosen (MSE clip search) when the sweep reaches it, from the error-updated weights, as in
    the original GPTQ grouping. Columns in natural order."""
    W = W.clone().double()
    H = H.clone().double()
    d = H.shape[0]
    dead = torch.diag(H) <= 0
    H[dead, dead] = 1.0
    W[:, dead] = 0.0
    qmax = qmax_of(bits)
    for attempt in range(4):
        try:
            Hd = H + torch.eye(d, dtype=H.dtype, device=H.device) * damp * torch.diag(H).mean()
            U = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(Hd)), upper=True)
            break
        except torch.linalg.LinAlgError:
            if attempt == 3:
                raise
            damp *= 10.0
    Q = torch.zeros_like(W)
    for i in range(d):
        if i % group == 0:
            s = mse_scales(W[:, i:i + group].float(), bits).double()
        q = _round_to_grid(W[:, i:i + 1], s, qmax)
        Q[:, i:i + 1] = q
        err = (W[:, i:i + 1] - q) / U[i, i]
        if i + 1 < d:
            W[:, i + 1:] -= err * U[i:i + 1, i + 1:]
    return Q


def attention_pre_proj(attn: torch.nn.MultiheadAttention, x: torch.Tensor, mask) -> torch.Tensor:
    """The input of ``attn.out_proj`` for self-attention on ``x`` (L, N, d), recomputed
    explicitly (``nn.MultiheadAttention`` uses its weights inside a fused call)."""
    L, N, d = x.shape
    h = attn.num_heads
    q, k, v = F.linear(x, attn.in_proj_weight, attn.in_proj_bias).chunk(3, dim=-1)
    q, k, v = (t.reshape(L, N * h, d // h).transpose(0, 1) for t in (q, k, v))     # (N*h, L, hd)
    s = q @ k.transpose(1, 2) / math.sqrt(d // h)
    if mask is not None:
        s = s + mask
    return (s.softmax(-1) @ v).transpose(0, 1).reshape(L, N, d)


@torch.no_grad()
def gptq_clip_text(clip_model, tokens: torch.Tensor, bits: int, emb_bits: int, damp: float = 0.01,
                   group: int = 0) -> dict:
    """Quantize ``clip_model``'s text path in place. ``tokens`` (N, 77) from ``clip.tokenize``.
    ``group`` > 0: one scale per group of input columns (``gptq_grouped``); 0: per output channel."""
    dev = clip_model.token_embedding.weight.device
    tokens = tokens.to(dev)
    eot = tokens.argmax(dim=-1)
    keep = (torch.arange(tokens.shape[1], device=dev)[None, :] <= eot[:, None]).T     # (L, N)
    rows = lambda t: t[keep]                                                          # (L, N, d) -> (rows, d)
    errs: List[float] = []

    def gptq_(w: torch.nn.Parameter, stats: LayerStats, transpose: bool = False):
        W = w.data.T if transpose else w.data
        if group:
            q = gptq_grouped(W.float(), stats.H[0], bits, group, damp).to(W.dtype)
        else:
            q = quant_gptq(W.float(), bits, stats, damp=damp)
        errs.append(float((q - W.float()).norm() / W.float().norm()))
        w.data.copy_((q.T if transpose else q).to(w.dtype))

    emb = clip_model.token_embedding.weight
    emb.data.copy_(fake_quantize_tensor(emb.data.float(), emb_bits, per_channel_dim=0).to(emb.dtype))
    dt = clip_model.text_projection.dtype                                            # as Light-T2M (visual is None)
    x = clip_model.token_embedding(tokens).type(dt) + clip_model.positional_embedding.type(dt)
    x = x.permute(1, 0, 2)                                                            # (L, N, d)
    for blk in clip_model.transformer.resblocks:
        h = blk.ln_1(x)
        gptq_(blk.attn.in_proj_weight, _second_moment(rows(h)))
        o = attention_pre_proj(blk.attn, h, blk.attn_mask)
        gptq_(blk.attn.out_proj.weight, _second_moment(rows(o)))
        x = x + blk.attention(h)
        h2 = blk.ln_2(x)
        gptq_(blk.mlp.c_fc.weight, _second_moment(rows(h2)))
        a = blk.mlp.gelu(blk.mlp.c_fc(h2))
        gptq_(blk.mlp.c_proj.weight, _second_moment(rows(a)))
        x = x + blk.mlp(h2)
    f = clip_model.ln_final(x.permute(1, 0, 2))[torch.arange(tokens.shape[0], device=dev), eot]   # (N, d)
    gptq_(clip_model.text_projection, _second_moment(f), transpose=True)              # used as f @ P
    return {"bits": bits, "emb_bits": emb_bits, "damp": damp, "group": group, "calib_sequences": int(tokens.shape[0]),
            "calib_token_rows": int(keep.sum()), "weights_gptq": len(errs),
            "mean_rel_weight_change": sum(errs) / len(errs)}
