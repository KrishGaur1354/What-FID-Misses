"""FID under MARDM's evaluator: is FID's blindness to physical damage specific to the Guo et al. evaluator?

MARDM (Meng et al., CVPR 2025) showed that the standard evaluator is sensitive to noise in redundant feature
dimensions, and trained a replacement on the first 67 channels of the HumanML3D features (root and joint
positions). This scores saved features with it: first 67 channels of generated and real motion, normalised
with MARDM's eval_mean / eval_std, zero-padded to 196 frames, through its movement and motion encoders;
FID against the real embeddings of the same replication, as the MARDM repository does.

Real features are read on the data server only and nothing but statistics is written.

    python tools/mardm_fid.py --mardm vendor/mardm --feats $OUT/feats --out $OUT/mardm_fid.json

Writes, per label: FID per replication, the mean, and the Guo FID when given (--guo LABEL=FID).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import linalg


def load_encoders(mardm: Path, device: str):
    os.chdir(mardm)
    sys.path.insert(0, str(mardm))
    from utils.evaluators import MotionEncoderBiGRUCo, MovementConvEncoder
    movement = MovementConvEncoder(67, 512, 512)
    motion = MotionEncoderBiGRUCo(input_size=512, hidden_size=1024, output_size=512, device=device)
    ck = torch.load(Path("checkpoints/t2m/text_mot_match/model/finest.tar"), map_location=device)
    movement.load_state_dict(ck["movement_encoder"])
    motion.load_state_dict(ck["motion_encoder"])
    return movement.to(device).eval(), motion.to(device).eval()


def embed(path: Path, movement, motion, mean, std, device: str, batch: int = 32) -> np.ndarray:
    z = np.load(path)
    feats, lens = z["feats"], z["m_lens"].astype(int)                   # read once
    ends = np.cumsum(lens)
    order = np.argsort(-lens)
    out = []
    with torch.no_grad():
        for b in range(0, len(order), batch):
            idx = order[b:b + batch]
            T = 196
            x = np.zeros((len(idx), T, 67), np.float32)
            for k, i in enumerate(idx):
                c = feats[ends[i] - lens[i]:ends[i]]
                x[k, :len(c)] = (c - mean) / std
            mv = movement(torch.from_numpy(x).to(device))
            out.append(motion(mv, torch.from_numpy(lens[idx].copy()).to(device) // 4).cpu().numpy())
    return np.concatenate(out)


def fid(a: np.ndarray, b: np.ndarray) -> float:
    mu1, mu2 = a.mean(0), b.mean(0)
    s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    covmean = linalg.sqrtm(s1 @ s2)
    if not np.isfinite(covmean).all():
        eps = np.eye(s1.shape[0]) * 1e-6
        covmean = linalg.sqrtm((s1 + eps) @ (s2 + eps))
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * covmean.real))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mardm", required=True, type=Path)
    ap.add_argument("--feats", required=True, type=Path, help="folder with <label>_rep<r>.npz; real ones in feats_gt/")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--guo", action="append", default=[], metavar="LABEL=FID")
    args = ap.parse_args()
    feats = args.feats.resolve()
    gt = feats.with_name(feats.name + "_gt")
    out_path = args.out.resolve()
    device = "cuda"
    movement, motion = load_encoders(args.mardm.resolve(), device)
    mean = np.load("utils/eval_mean_std/t2m/eval_mean.npy").astype(np.float32)
    std = np.load("utils/eval_mean_std/t2m/eval_std.npy").astype(np.float32)
    guo = dict((k, float(v)) for k, v in (s.split("=") for s in args.guo))

    real = {}
    for p in sorted(gt.glob("real_rep*.npz")):
        real[int(p.stem.split("rep")[1])] = embed(p, movement, motion, mean, std, device)
    if not real:
        raise SystemExit(f"no real features in {gt}")
    res = {"reps": sorted(real), "clips": {r: len(v) for r, v in real.items()}, "labels": {}}
    if 0 in real and 1 in real:
        res["real_rep0_vs_rep1"] = fid(real[0], real[1])              # the floor: two crops of real motion
        print(f"real rep 0 against rep 1: FID {res['real_rep0_vs_rep1']:.4f}", flush=True)
    labels = sorted({p.stem.rsplit("_rep", 1)[0] for p in feats.glob("*_rep*.npz")})
    for lab in labels:
        vals = {r: fid(embed(feats / f"{lab}_rep{r}.npz", movement, motion, mean, std, device), real[r])
                for r in sorted(real) if (feats / f"{lab}_rep{r}.npz").exists()}
        mean_fid = float(np.mean(list(vals.values())))
        res["labels"][lab] = {"fid_by_rep": vals, "fid_mean": mean_fid, "guo_fid": guo.get(lab)}
        print(f"{lab:20s} MARDM FID {mean_fid:.4f} ({', '.join(f'{v:.4f}' for v in vals.values())})"
              + (f"   Guo FID {guo[lab]:.4f}" if lab in guo else ""), flush=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=1))
    print(f"wrote {out_path} (statistics only)")


if __name__ == "__main__":
    main()
