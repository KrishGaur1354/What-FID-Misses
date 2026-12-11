"""Text-side variants for Light-T2M: round-to-nearest weights for the CLIP text encoder, and
noise of known size on the text embedding (CLIP stage 1, the authors' research log 2026-10-14l).

Light-T2M encodes ``captions + [""] * B`` in one call and the denoiser reads only ``text_emb``
(the pooled, projected end-of-text feature). The first B rows feed the conditional branch,
the empty-caption rows the unconditional one. Quantizing CLIP therefore changes both guidance
branches together; the ``cond`` option keeps the unconditional rows at full precision, to
separate the two effects.

Specs (``--text LABEL=SPEC`` in ``tools/eval_biomech.py``):
    rtn:B[:noemb][:cond]   per-channel symmetric RTN at B bits of every CLIP text matmul weight
                           (attention in/out projections, MLP, text projection) and the token
                           embedding (per-token scale); ``noemb`` keeps the token embedding FP;
                           ``cond`` applies the quantized encoder to the conditional rows only
    gptq:B[:embE][:gG][:cond]  GPTQ at B bits (haarq.text_gptq), calibrated on TRAIN captions passed
                           as ``calib_captions``; token embedding rounded per token at E bits (default B);
                           ``gG``: one scale per G input columns (default: per output channel)
    noise:R[:both]         Gaussian noise with norm R x the row's norm, added to the conditional
                           rows of ``text_emb`` (``both``: to every row); fixed seed per call
    dyn8[:skipb0][:cond]   ONNX Runtime's dynamic 8-bit quantization of the text encoder (the Pi 5 graphs
                           ``clip_text_dyn.onnx`` / ``clip_text_dynb0.onnx``, UPDATES 2026-11-25b/c), simulated:
                           the 49 matmul weights (in / out projections, c_fc, c_proj, text projection)
                           per-channel symmetric INT8 (scale max|w|/127), and the input of each of those
                           matmuls quantized per call as DynamicQuantizeLinear does (UINT8, per tensor,
                           asymmetric, range including 0, round half to even). Ranges are taken per caption,
                           as on the board, where each caption is its own batch-1 call. ``skipb0`` keeps
                           block 0's MLP output projection (weight and input) in float. The token embedding
                           stays FP (a Gather, not quantized by the dynamic quantizer).
LayerNorms, biases and the positional embedding stay FP.
"""
from __future__ import annotations

import contextlib
from typing import Iterator, List, Tuple

import torch

from haarq.weight_quant import fake_quantize_tensor


def clip_matmul_weights(clip_model, embedding: bool = True) -> List[Tuple[str, torch.nn.Parameter, int]]:
    """(name, parameter, output-channel axis) of the weights RTN touches."""
    out = []
    for name, p in clip_model.transformer.named_parameters():
        if name.endswith(("in_proj_weight", "out_proj.weight", "c_fc.weight", "c_proj.weight")):
            out.append((f"transformer.{name}", p, 0))
    out.append(("text_projection", clip_model.text_projection, 1))        # used as x @ P: columns are outputs
    if embedding:
        out.append(("token_embedding.weight", clip_model.token_embedding.weight, 0))   # one scale per token
    return out


def text_param_counts(clip_model) -> dict:
    """Parameters of the text path (the visual tower is dropped by Light-T2M)."""
    total = sum(p.numel() for n, p in clip_model.named_parameters() if not n.startswith("visual."))
    mm = sum(p.numel() for _, p, _ in clip_matmul_weights(clip_model, embedding=False))
    emb = clip_model.token_embedding.weight.numel()
    return {"text_total": total, "matmul": mm, "token_embedding": emb, "other_fp": total - mm - emb}


def text_bytes(clip_model, bits: int, embedding: bool = True, emb_bits: int = None) -> float:
    """Storage of the text path: matmul weights at ``bits``, the token embedding at ``emb_bits``
    (default ``bits``; FP32 if ``embedding`` is False), one FP16 scale per output channel,
    everything else FP32."""
    c = text_param_counts(clip_model)
    eb = bits if emb_bits is None else emb_bits
    q_bits = c["matmul"] * bits + (c["token_embedding"] * eb if embedding else 0)
    fp = c["text_total"] - c["matmul"] - (c["token_embedding"] if embedding else 0)
    scales = sum(p.shape[ax] for _, p, ax in clip_matmul_weights(clip_model, embedding))
    return q_bits / 8 + scales * 2 + fp * 4


def parse_text_spec(spec: str) -> dict:
    parts = spec.split(":")
    kind = parts[0]
    if kind == "rtn":
        return {"kind": "rtn", "bits": int(parts[1]), "embedding": "noemb" not in parts[2:],
                "cond_only": "cond" in parts[2:]}
    if kind == "gptq":
        emb = [int(x[3:]) for x in parts[2:] if x.startswith("emb")]
        grp = [int(x[1:]) for x in parts[2:] if x.startswith("g") and x[1:].isdigit()]
        return {"kind": "gptq", "bits": int(parts[1]), "emb_bits": emb[0] if emb else int(parts[1]),
                "group": grp[0] if grp else 0, "embedding": True, "cond_only": "cond" in parts[2:]}
    if kind == "noise":
        return {"kind": "noise", "rel": float(parts[1]), "both": "both" in parts[2:]}
    if kind == "dyn8":
        return {"kind": "dyn8", "bits": 8, "embedding": False, "skip_b0": "skipb0" in parts[1:],
                "cond_only": "cond" in parts[1:]}
    raise ValueError(f"unknown text spec {spec!r}")


def dynamic_quantize_uint8(x: torch.Tensor, keep_dim: int) -> torch.Tensor:
    """Quantize-dequantize as ONNX DynamicQuantizeLinear, one range per index of ``keep_dim``:
    scale = (max(x_max, 0) - min(x_min, 0)) / 255, zero point = round(-min / scale) in [0, 255],
    q = clamp(round(x / scale) + zero point, 0, 255) (torch.round: half to even, as ONNX)."""
    dims = tuple(d for d in range(x.dim()) if d != keep_dim % x.dim())
    xf = x.float()
    lo = xf.amin(dim=dims, keepdim=True).clamp(max=0)
    hi = xf.amax(dim=dims, keepdim=True).clamp(min=0)
    scale = (hi - lo) / 255.0
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    zp = torch.round(-lo / scale).clamp(0, 255)
    q = (torch.round(xf / scale) + zp).clamp(0, 255)
    return ((q - zp) * scale).to(x.dtype)


def _dyn8_attention(blk):
    """CLIP's ResidualAttentionBlock.attention with both projection inputs dynamically quantized
    (x is sequence-first, (L, N, D)); the weights are already fake-quantized in place."""
    import math
    import torch.nn.functional as F
    mha = blk.attn

    def attention(x):
        L, N, D = x.shape
        h = mha.num_heads
        hd = D // h
        qkv = F.linear(dynamic_quantize_uint8(x, 1), mha.in_proj_weight, mha.in_proj_bias)
        q, k, v = qkv.chunk(3, dim=-1)
        q, k, v = (t.reshape(L, N * h, hd).transpose(0, 1) for t in (q, k, v))
        a = (q @ k.transpose(1, 2)) / math.sqrt(hd)
        if blk.attn_mask is not None:
            a = a + blk.attn_mask.to(dtype=a.dtype, device=a.device)
        o = (a.softmax(dim=-1) @ v).transpose(0, 1).reshape(L, N, D)
        return F.linear(dynamic_quantize_uint8(o, 1), mha.out_proj.weight, mha.out_proj.bias)
    return attention


def _empty_rows(text) -> torch.Tensor:
    return torch.tensor([t == "" for t in text], dtype=torch.bool)


@contextlib.contextmanager
def text_variant(model, spec: str, seed: int = 0, calib_captions=None) -> Iterator[dict]:
    """Apply a text-side variant to ``model.text_encoder`` (Light-T2M's CLIP wrapper) for the
    duration of the block; weights and ``forward`` are restored on exit."""
    s = parse_text_spec(spec)
    enc = model.text_encoder
    clip_model = enc.clip_model
    orig_forward = enc.forward
    info = {"spec": spec, **s}
    backup = {}
    fp_uncond = {}
    calls = [0]
    patched, hooks = [], []
    try:
        if s["kind"] == "dyn8":
            dev = next(clip_model.parameters()).device
            skip = {"transformer.resblocks.0.mlp.c_proj.weight"} if s["skip_b0"] else set()
            with torch.no_grad():
                if s["cond_only"]:
                    fp_uncond["emb"] = orig_forward([""], dev)["text_emb"].detach().clone()
                for name, p, ax in clip_matmul_weights(clip_model, False):
                    if name in skip:
                        continue
                    backup[name] = p.detach().clone()
                    p.copy_(fake_quantize_tensor(p.detach().float(), 8, per_channel_dim=ax).to(p.dtype))
            pre = lambda m, args: (dynamic_quantize_uint8(args[0], 1),)          # (L, N, D) inputs
            for i, blk in enumerate(clip_model.transformer.resblocks):
                patched.append((blk, blk.__dict__.get("attention")))
                blk.attention = _dyn8_attention(blk)
                hooks.append(blk.mlp.c_fc.register_forward_pre_hook(pre))
                if not (s["skip_b0"] and i == 0):
                    hooks.append(blk.mlp.c_proj.register_forward_pre_hook(pre))
            # text projection input: the gathered end-of-text row of ln_final, one range per row
            hooks.append(clip_model.ln_final.register_forward_hook(
                lambda m, args, out: dynamic_quantize_uint8(out.reshape(-1, out.shape[-1]), 0).reshape(out.shape)))
            info["params_quantized"] = sum(b.numel() for b in backup.values())
            info["matmuls_quantized"] = len(backup)
        if s["kind"] in ("rtn", "gptq"):
            dev = next(clip_model.parameters()).device
            with torch.no_grad():
                if s["cond_only"]:                         # the FP empty-caption embedding, once
                    fp_uncond["emb"] = orig_forward([""], dev)["text_emb"].detach().clone()
                for name, p, ax in clip_matmul_weights(clip_model, s["embedding"]):
                    backup[name] = p.detach().clone()
                    if s["kind"] == "rtn":
                        p.copy_(fake_quantize_tensor(p.detach().float(), s["bits"], per_channel_dim=ax).to(p.dtype))
            if s["kind"] == "gptq":
                if not calib_captions:
                    raise ValueError("gptq needs calib_captions (train split)")
                import clip
                from haarq.text_gptq import gptq_clip_text
                tokens = clip.tokenize(list(calib_captions) + [""], truncate=True)
                info.update(gptq_clip_text(clip_model, tokens, s["bits"], s["emb_bits"], group=s["group"]))
            info["params_quantized"] = sum(b.numel() for b in backup.values())
            info["text_bytes"] = text_bytes(clip_model, s["bits"], s["embedding"], s.get("emb_bits"))
            if s.get("group"):                             # one FP16 scale per group instead of per row
                info["text_bytes"] += 2 * sum(p.numel() for _, p, _ in clip_matmul_weights(clip_model, False)) / s["group"]
            info["text_bytes_fp32"] = 4.0 * text_param_counts(clip_model)["text_total"]

        def forward(text, device, **kw):
            out = orig_forward(text, device, **kw)
            emb = out["text_emb"]
            empty = _empty_rows(text).to(emb.device)
            if s["kind"] in ("rtn", "gptq", "dyn8") and s["cond_only"] and empty.any():
                emb = emb.clone()
                emb[empty] = fp_uncond["emb"].to(emb.dtype).expand(int(empty.sum()), -1)
            elif s["kind"] == "noise":
                g = torch.Generator(device=emb.device).manual_seed(seed * 100003 + calls[0])
                calls[0] += 1
                rows = torch.ones_like(empty) if s["both"] else ~empty
                n = torch.randn(emb.shape, generator=g, device=emb.device, dtype=torch.float32)
                n = n / n.norm(dim=-1, keepdim=True) * emb.float().norm(dim=-1, keepdim=True) * s["rel"]
                emb = torch.where(rows[:, None], emb + n.to(emb.dtype), emb)
            out = dict(out)
            out["text_emb"] = emb
            return out

        enc.forward = forward
        yield info
    finally:
        enc.forward = orig_forward
        for hk in hooks:
            hk.remove()
        for blk, attr in patched:
            if attr is None:
                del blk.attention
            else:
                blk.attention = attr
        if backup:
            with torch.no_grad():
                for name, p, _ in clip_matmul_weights(clip_model, True):
                    if name in backup:
                        p.copy_(backup[name])
