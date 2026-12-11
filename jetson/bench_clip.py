"""Time the CLIP ViT-B/32 text encoder of Light-T2M on the Jetson (the part `bench_t2m.py` leaves out).

Laptop (needs the `clip` package): tokenize TRAIN-split captions and save reference embeddings
    python bench_clip.py tokens --captions results/train_captions_256.txt --n 64 --seed 0 \
        --out results/onnx/clip_tokens.npz
Board (needs only torch, the OpenAI weights file ViT-B-32.pt and a copy of clip/model.py
saved as clip_model.py next to this script):
    python bench_clip.py time --weights ~/onnx_test/ViT-B-32.pt --tokens ~/onnx_test/clip_tokens.npz \
        --out ~/phasej/clip.json

The forward pass is the one in Light-T2M (`src/models/nets/text_encoder.py`, class CLIP):
token embedding, transformer, final norm, end-of-text feature times the text projection,
in FP32 (Light-T2M leaves `convert_weights` commented out). FP16 (autocast) is timed as
well, for reference only. One motion needs one caption (the empty caption of the unconditional
branch can be encoded once), so batch 1 is the per-motion cost; batch 2 is also timed.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np


def text_forward(m, tokens, torch):
    x = m.token_embedding(tokens).type(m.text_projection.dtype)
    x = x + m.positional_embedding.type(m.text_projection.dtype)
    x = m.transformer(x.permute(1, 0, 2)).permute(1, 0, 2)
    x = m.ln_final(x).type(m.text_projection.dtype)
    return x[torch.arange(x.shape[0], device=x.device), tokens.argmax(dim=-1)] @ m.text_projection


def load(weights, torch):
    try:
        from clip.model import build_model                            # laptop
    except ImportError:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from clip_model import build_model                            # board: copy of clip/model.py
    jit = torch.jit.load(str(Path(weights).expanduser()), map_location="cpu").eval()
    m = build_model(jit.state_dict()).float().eval()
    m.visual = None
    return m


def cmd_tokens(args):
    import clip
    import torch
    caps = [c.strip() for c in Path(args.captions).read_text(encoding="utf-8").splitlines() if c.strip()]
    rng = np.random.default_rng(args.seed)
    caps = [caps[i] for i in rng.permutation(len(caps))[:args.n]]
    tok = clip.tokenize(caps, truncate=True)
    m = load(Path.home() / ".cache/clip/ViT-B-32.pt", torch)
    with torch.no_grad():
        ref = text_forward(m, tok, torch).numpy()
    np.savez_compressed(args.out, tokens=tok.numpy().astype(np.int64), ref=ref.astype(np.float32),
                        split="train", n=len(caps), seed=args.seed)
    print(f"{len(caps)} train captions tokenized; reference embeddings {ref.shape}; wrote {args.out}")


def cmd_time(args):
    import torch
    pk = dict(np.load(Path(args.tokens).expanduser(), allow_pickle=False))   # read once
    if str(pk.get("split")) != "train":
        sys.exit("the token file is not marked split = train")
    dev = torch.device("cuda")
    t0 = time.time()
    m = load(args.weights, torch).to(dev)
    load_s = time.time() - t0
    tok = torch.from_numpy(pk["tokens"]).to(dev)
    with torch.no_grad():
        emb = text_forward(m, tok, torch).float().cpu().numpy()
    ref = pk["ref"]
    rel = float(np.linalg.norm(emb - ref) / np.linalg.norm(ref))
    print(f"model loaded in {load_s:.1f} s; FP32 output against the laptop reference: relative difference {rel:.2e}")
    res = {"load_s": load_s, "rel_diff_vs_laptop": rel, "reps": args.reps, "warmup": args.warmup, "timings": {}}
    import contextlib
    for prec in ("fp32", "fp16"):                                     # fp16 = autocast, weights stay FP32
        ctx = (lambda: torch.autocast("cuda", dtype=torch.float16)) if prec == "fp16" else contextlib.nullcontext
        for b in (1, 2):
            x = tok[:b]
            ts = []
            with torch.no_grad(), ctx():
                for i in range(args.warmup + args.reps):
                    torch.cuda.synchronize()
                    s = time.perf_counter()
                    text_forward(m, x, torch)
                    torch.cuda.synchronize()
                    if i >= args.warmup:
                        ts.append(1000 * (time.perf_counter() - s))
            q = sorted(ts)
            r = {"mean_ms": statistics.mean(ts), "median_ms": statistics.median(ts), "p95_ms": q[int(0.95 * (len(q) - 1))]}
            res["timings"][f"{prec}_batch{b}"] = r
            print(f"{prec} batch {b}: {r['mean_ms']:.2f} ms mean, {r['median_ms']:.2f} median, {r['p95_ms']:.2f} p95")
    if args.out:
        Path(args.out).expanduser().write_text(json.dumps(res, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("tokens")
    a.add_argument("--captions", required=True, help="text file, one TRAIN-split caption per line")
    a.add_argument("--n", type=int, default=64)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--out", required=True)
    b = sub.add_parser("time")
    b.add_argument("--weights", required=True, help="OpenAI ViT-B-32.pt")
    b.add_argument("--tokens", required=True)
    b.add_argument("--reps", type=int, default=200)
    b.add_argument("--warmup", type=int, default=20)
    b.add_argument("--out", default="")
    args = ap.parse_args()
    {"tokens": cmd_tokens, "time": cmd_time}[args.cmd](args)


if __name__ == "__main__":
    main()
