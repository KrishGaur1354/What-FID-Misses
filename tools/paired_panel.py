"""Paired change of the physics panel against a reference, from per_clip_<label>.csv files.

Reads the per-clip panels written by mogents_gen.py (generated motion only), pairs clips by name,
and reports for each configuration the change of the mean of every measure against the reference
(ratio of means minus one, in %) with a 95% bootstrap interval over clips, plus the FID of
replication 0 and the mean FID from summary_<label>.json when present.

    python tools/paired_panel.py --dir results/425745 --ref FP32
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

MEASURES = ("avg_jerk", "bls_violation_rate", "foot_sliding", "foot_sliding_h", "ground_penetration", "skate_ratio")
SHORT = {"avg_jerk": "jerk", "bls_violation_rate": "bone", "foot_sliding": "FS", "foot_sliding_h": "FS-h",
         "ground_penetration": "pen", "skate_ratio": "skate"}


def load(path: Path) -> dict:
    with open(path, newline="") as f:
        return {r["name"]: r for r in csv.DictReader(f)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", required=True, type=Path)
    ap.add_argument("--ref", default="FP32")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    ref = load(args.dir / f"per_clip_{args.ref}.csv")
    labels = sorted(p.stem[len("per_clip_"):] for p in args.dir.glob("per_clip_*.csv"))
    rng = np.random.default_rng(0)
    out = {}
    print(f"{'config':18s} {'FID':>14s} " + " ".join(f"{SHORT[m]:>22s}" for m in MEASURES))
    for lab in labels:
        cur = load(args.dir / f"per_clip_{lab}.csv")
        names = [n for n in cur if n in ref]
        idx = rng.integers(0, len(names), (args.boot, len(names)))
        row = {"clips": len(names)}
        cells = []
        for m in MEASURES:
            a = np.array([float(cur[n][m]) for n in names])
            b = np.array([float(ref[n][m]) for n in names])
            chg = a.mean() / b.mean() - 1
            bs = a[idx].mean(1) / b[idx].mean(1) - 1
            lo, hi = np.percentile(bs, [2.5, 97.5])
            row[m] = [round(100 * chg, 1), round(100 * lo, 1), round(100 * hi, 1)]
            cells.append(f"{100 * chg:+7.1f} [{100 * lo:+6.1f},{100 * hi:+6.1f}]")
        s = args.dir / f"summary_{lab}.json"
        fid = ""
        if s.exists():
            sm = json.loads(s.read_text())
            row["fid_mean"], row["fid_conf95"] = sm.get("fid_mean"), sm.get("fid_conf95")
            fid = f"{sm.get('fid_mean', float('nan')):.4f}"
        out[lab] = row
        print(f"{lab:18s} {fid:>14s} " + " ".join(f"{c:>22s}" for c in cells))
    if args.out:
        args.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
