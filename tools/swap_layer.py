"""Replace chosen weight tensors of a quantized Light-T2M checkpoint by max-abs INT8 of the FP32 weights ("+head 8-bit"
in the quantizer x fix matrix, the authors' research log 2026-11-09b). Valid because every quantizer used here (GPTQ, AdaRound, AWQ,
grouped rounding) quantizes each layer on its own: GPTQ compensates rounding errors within a layer only, AWQ's scales are
per layer, so one layer can be swapped without changing the others (as in the leave-one-out test of 2026-10-07d).

    python tools/swap_layer.py --ckpt $QDIR/hml3d_gptq_w4.ckpt --fp $LT2M/checkpoints/hml3d.ckpt \
        --key 'denoiser\\.m_output_proj\\.' --bits 8 --out $QDIR/fixmatrix/hml3d_gptq_w4_head8.ckpt
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from haarq import ptq  # noqa: E402


def swap(state_q: dict, state_fp: dict, pattern: str, bits: int) -> list:
    rx = re.compile(pattern)
    keys = [k for k, v in state_fp.items() if rx.search(k) and k.endswith(".weight") and torch.is_tensor(v) and v.dim() >= 2]
    for k in keys:
        state_q[k] = ptq.quant_maxabs(state_fp[k].float(), bits).to(state_fp[k].dtype)
    return keys


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt", required=True, help="quantized checkpoint")
    ap.add_argument("--fp", required=True, help="FP32 checkpoint the swapped weights come from")
    ap.add_argument("--key", required=True, help="regex of state_dict keys to swap")
    ap.add_argument("--bits", type=int, default=8)
    ap.add_argument("--repo", default="", help="Light-T2M repo root (the ckpt pickles its src package)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.repo:
        sys.path.insert(0, str(Path(args.repo).resolve()))
    q = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    fp = torch.load(args.fp, map_location="cpu", weights_only=False)
    sq = q["state_dict"] if "state_dict" in q else q
    sf = fp["state_dict"] if "state_dict" in fp else fp
    keys = swap(sq, sf, args.key, args.bits)
    if not keys:
        sys.exit(f"no weight matched {args.key!r}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(q, args.out)
    meta = {"source": args.ckpt, "fp": args.fp, "swapped": keys, "bits": args.bits, "method": "maxabs per output channel"}
    Path(args.out).with_suffix(".json").write_text(json.dumps(meta, indent=1))
    print(f"{Path(args.out).name}: {len(keys)} tensor(s) at max-abs INT{args.bits}: {keys}")


if __name__ == "__main__":
    main()
