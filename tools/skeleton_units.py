"""Measure the length unit of KIT-ML joints against HumanML3D (run on the data server, inside a job).

Compares median bone lengths of the same anatomical bones (thigh, shin, upper arm, forearm)
in KIT-ML ``new_joints`` and HumanML3D ``new_joints`` (metres) over the train split, and
prints the ratio that converts KIT-ML units to metres. Writes statistics only (medians and
counts), never motion, so the JSON may leave the data server.

    python tools/skeleton_units.py --kit /work/$USER/KIT-ML --hml /work/$USER/HumanML3D/HumanML3D \
        --n 300 --out results/kit/skeleton_units.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from haarq.skeletons import HML3D, KIT  # noqa: E402

# the same anatomical bones as (parent, child) in each skeleton (sides need not match)
BONES = {
    "thigh": [((1, 4), (2, 5)), ((11, 12), (16, 17))],
    "shin": [((4, 7), (5, 8)), ((12, 13), (17, 18))],
    "upper_arm": [((16, 18), (17, 19)), ((5, 6), (8, 9))],
    "forearm": [((18, 20), (19, 21)), ((6, 7), (9, 10))],
}


def median_lengths(root: Path, n: int, which: int, seed: int = 0) -> dict:
    names = [l.strip() for l in (root / "train.txt").read_text().splitlines() if l.strip()]
    names = [names[i] for i in np.random.default_rng(seed).permutation(len(names))[:n]]
    out = {k: [] for k in BONES}
    used = 0
    for name in names:
        f = root / "new_joints" / f"{name}.npy"
        if not f.exists():
            continue
        j = np.load(f).astype(np.float64)
        for bone, pairs in BONES.items():
            for p, c in pairs[which]:
                out[bone].append(float(np.median(np.linalg.norm(j[:, c] - j[:, p], axis=-1))))
        used += 1
    return {"clips": used, **{k: float(np.median(v)) for k, v in out.items()}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--kit", required=True, type=Path)
    ap.add_argument("--hml", required=True, type=Path)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    hml = median_lengths(args.hml, args.n, 0)
    kit = median_lengths(args.kit, args.n, 1)
    ratios = {k: hml[k] / kit[k] for k in BONES}
    res = {"hml3d_median_m": hml, "kit_median_units": kit, "metres_per_kit_unit": ratios,
           "suggested_unit_to_m": float(np.median(list(ratios.values()))),
           "spread": float(np.max(list(ratios.values())) / np.min(list(ratios.values())))}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
