"""Bake weight-only PTQ into a Light-T2M checkpoint for the official evaluator.

Weight-only fake-quant replaces each weight by its dequantized INTb value, so saving
those values back into the FP32 state_dict gives a checkpoint that behaves *exactly* like
the quantized model. Light-T2M's unmodified ``src/eval.py`` can then score it with the
canonical HumanML3D protocol (FID / R-Precision / MM-Dist / Diversity / MModality):

    python tools/quantize_ckpt.py --ckpt $LT2M/checkpoints/hml3d.ckpt \
        --bits 8 7 6 5 4 --out-dir $LT2M/checkpoints/quant
    # -> hml3d_int8.ckpt ... hml3d_int4.ckpt + quant_manifest.json      (max-abs, as before)

    python tools/quantize_ckpt.py --ckpt ... --out-dir ... --bits 6 5 4 \
        --method gptq --calib $LT2M/checkpoints/quant/calib_train.pt
    # -> hml3d_gptq_w6.ckpt ... + quant_manifest_gptq.json

Methods (``haarq.ptq``): maxabs (default), mse_clip, group (``--group-size`` 64 or 128),
gptq and awq (both need ``--calib`` from ``tools/calibrate.py``, train split only).
A layer without calibration statistics falls back to mse_clip and is listed in the
manifest.

Layer selection works on the state_dict (no model instantiation): every
``<prefix>*.weight`` tensor with >=2 dims (Linear / Conv) is quantized, minus keys
matching ``--exclude``. Max-abs compression must match the July RunPod run (INT8 3.69x,
INT4 6.71x); if it differs, the layer set differs.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from haarq import ptq  # noqa: E402


def select_keys(state: dict, prefix: str, exclude: str) -> list:
    rx = re.compile(exclude) if exclude else None
    return [k for k, v in state.items()
            if k.startswith(prefix) and k.endswith(".weight")
            and torch.is_tensor(v) and v.is_floating_point() and v.dim() >= 2
            and not (rx and rx.search(k))]


def conv_groups(w: torch.Tensor, stats=None) -> int:
    """Groups of the layer a weight belongs to: from the statistics if there are any,
    else a (out, 1, k) conv weight is taken to be depthwise."""
    if stats is not None:
        return int(stats.H.shape[0])
    return int(w.shape[0]) if (w.dim() == 3 and w.shape[1] == 1) else 1


def size_bytes(state: dict, prefix: str, qkeys: set, bits: int, method: str = "maxabs",
               group_size: int = 64, layer_method: dict = None, stats: dict = None) -> tuple:
    """(quantized_bytes, fp32_bytes) over the prefix params: INTb weights + FP16 side
    information (scales; AWQ's input scales), everything else FP32. For max-abs this is
    the accounting of ``haarq.weight_quant.model_size_bytes``."""
    q = fp = 0.0
    for k, v in state.items():
        if not (k.startswith(prefix) and torch.is_tensor(v) and v.is_floating_point()):
            continue
        n = v.numel()
        fp += n * 4.0
        if k in qkeys:
            m = (layer_method or {}).get(k, method)
            q += ptq.weight_bytes(v, bits, m, group_size, conv_groups(v, (stats or {}).get(k)))
        else:
            q += n * 4.0
    return q, fp


def tag_of(method: str, group_size: int) -> str:
    return f"group{group_size}" if method == "group" else method


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt", required=True, help="FP32 Light-T2M checkpoint (hml3d.ckpt)")
    ap.add_argument("--bits", type=int, nargs="+", default=[8, 7, 6, 5, 4])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--method", default="maxabs", choices=ptq.METHODS)
    ap.add_argument("--group-size", type=int, default=64, help="for --method group")
    ap.add_argument("--calib", default="", help="statistics from tools/calibrate.py (gptq, awq)")
    ap.add_argument("--tag", default="", help="name used in file names instead of the method "
                                              "(e.g. gptq_n16 for a calibration variant)")
    ap.add_argument("--prefix", default="denoiser.",
                    help="state_dict key prefix of the module to quantize")
    ap.add_argument("--exclude", default=r"embed",
                    help="regex of keys to keep FP32 (default: embeddings)")
    ap.add_argument("--repo", default=os.environ.get("LIGHT_T2M_DIR", ""),
                    help="Light-T2M repo root (the ckpt pickles its `src` package)")
    args = ap.parse_args()

    if args.method in ptq.CALIBRATED and not args.calib:
        sys.exit(f"--method {args.method} needs --calib (run tools/calibrate.py on the train split)")
    if args.repo:
        sys.path.insert(0, str(Path(args.repo).resolve()))
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    state = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
    keys = select_keys(state, args.prefix, args.exclude)
    if not keys:
        prefixes = sorted({k.split(".")[0] + "." for k in state})
        sys.exit(f"no weights matched prefix {args.prefix!r}; top-level prefixes: {prefixes}")

    stats, calib_meta = {}, None
    if args.calib:
        from haarq.ptq_calib import load_stats
        stats, calib_meta = load_stats(args.calib)
        # "none" = data-free calibration (hand-written or empty prompts, no dataset loaded)
        if calib_meta.get("split") not in ("train", "none"):
            sys.exit(f"calibration statistics are from split {calib_meta.get('split')!r}; "
                     "only train (or data-free) is allowed, never test")

    # a calibrated method falls back to mse_clip on layers it has no statistics for
    layer_method = {}
    for k in keys:
        m = args.method
        if m in ptq.CALIBRATED:
            try:
                stats[k].check(state[k])
            except (KeyError, ValueError):
                m = "mse_clip"
        layer_method[k] = m
    fallback = [k for k in keys if layer_method[k] != args.method]

    n_q = sum(state[k].numel() for k in keys)
    kept_fp = [k for k, v in state.items() if k.startswith(args.prefix) and torch.is_tensor(v)
               and v.is_floating_point() and k not in keys]
    n_all = n_q + sum(state[k].numel() for k in kept_fp)
    tag = args.tag or tag_of(args.method, args.group_size)
    print(f"{tag}: {len(keys)} weight tensors under {args.prefix!r} "
          f"({n_q/1e6:.3f}M of {n_all/1e6:.3f}M params) will be quantized"
          + (f"; {len(fallback)} without usable statistics fall back to mse_clip" if fallback else ""))

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(args.ckpt).stem
    manifest = {
        "source": str(args.ckpt), "method": args.method, "tag": tag,
        "group_size": args.group_size if args.method == "group" else None,
        "prefix": args.prefix, "exclude": args.exclude,
        "quantized_keys": keys, "kept_fp32_keys": kept_fp,
        "fallback_to_mse_clip": fallback,
        "params_quantized": n_q, "params_total": n_all,
        "calibration": ({"file": str(args.calib), **{k: calib_meta.get(k) for k in (
            "split", "source", "data_file", "n_clips", "seed", "batch_size", "inputs", "sampler_steps", "guidance_scale",
            "fast_vs_slow_max_abs_diff", "git_commit", "job_id")}} if calib_meta else None),
        "seeds": {"calibration": calib_meta.get("seed") if calib_meta else None,
                  "quantizer": "deterministic (no random numbers)"},
        "git_commit": git_commit(), "job_id": os.environ.get("SLURM_JOB_ID", ""),
        "gpu_hours": None,          # filled in from `sacct` after the job (the authors' research log cost log)
        "variants": [],
    }
    for bits in args.bits:
        t0 = time.time()
        qstate = dict(state)
        out_err = out_err_maxabs = 0.0
        for k in keys:
            w = state[k].float()
            wq = ptq.quantize_weight(w, bits, layer_method[k], args.group_size, stats.get(k))
            qstate[k] = wq.to(state[k].dtype)
            if k in stats and layer_method[k] in ptq.CALIBRATED:
                out_err += ptq.output_error(w, wq, stats[k])
                out_err_maxabs += ptq.output_error(w, ptq.quant_maxabs(w, bits), stats[k])
        qckpt = dict(ckpt)
        if "state_dict" in ckpt:
            qckpt["state_dict"] = qstate
        else:
            qckpt = qstate
        name = f"{stem}_int{bits}.ckpt" if args.method == "maxabs" else f"{stem}_{tag}_w{bits}.ckpt"
        path = out / name
        torch.save(qckpt, path)
        qb, fb = size_bytes(state, args.prefix, set(keys), bits, args.method, args.group_size,
                            layer_method, stats)
        max_err = max((qstate[k] - state[k]).abs().max().item() for k in keys)
        rel_mse = (sum(((qstate[k].double() - state[k].double()) ** 2).sum().item() for k in keys)
                   / sum((state[k].double() ** 2).sum().item() for k in keys))
        variant = {"bits": bits, "path": str(path), "compression": fb / qb,
                   "bits_per_quantized_weight": (qb - (fb - n_q * 4.0)) * 8.0 / n_q,
                   "max_abs_dw": max_err, "rel_weight_mse": rel_mse,
                   "seconds": round(time.time() - t0, 1)}
        line = (f"{tag} W{bits}: {path.name}  compression {fb/qb:.2f}x  "
                f"rel. weight MSE {rel_mse:.2e}  max|dw| {max_err:.2e}")
        if out_err_maxabs > 0:
            variant["output_error_vs_maxabs"] = out_err / out_err_maxabs
            line += f"  layer output error {100 * out_err / out_err_maxabs:.0f}% of max-abs"
        print(line, flush=True)
        manifest["variants"].append(variant)
    mname = "quant_manifest.json" if args.method == "maxabs" else f"quant_manifest_{tag}.json"
    (out / mname).write_text(json.dumps(manifest, indent=2))
    print(f"wrote {out / mname}")


if __name__ == "__main__":
    main()
