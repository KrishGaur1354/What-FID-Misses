"""Does a light temporal filter remove the jerk that 8-bit activations add? (CPU only)

Reads joints saved by ``eval_biomech.py --save-joints`` (``<label>_rep0.npz``: float16
joints concatenated over clips, ``m_lens``, contact labels), applies a Savitzky-Golay
filter along time to every joint coordinate of every clip, and reports the physics panel
before and after, together with how far the filter moves the joints.

    python tools/smooth_joints.py --joints results/374932/w8a8/joints \
        --labels real FP32 W8A32 W8A8_step W8A8_step_scanfp --out results/374932/smooth

Filters: window / polynomial order pairs, default 5/2, 7/2, 7/3, 9/3 (frames at 20 fps).
Contact labels are the ones saved with the joints (unfiltered), so foot sliding is
measured on the same contact frames before and after.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from haarq.analysis import md_table                                                  # noqa: E402
from haarq.biomech import (average_jerk, bone_length_stability, foot_sliding,        # noqa: E402
                           foot_sliding_height, ground_contact_metrics)

METRICS = ("avg_jerk", "foot_sliding", "foot_sliding_h", "bls_violation_rate", "ground_penetration")


def clip_metrics(j: np.ndarray, contacts: np.ndarray) -> list:
    j = j.astype(np.float64)
    return [average_jerk(j), foot_sliding(j, contacts=contacts), foot_sliding_height(j),
            bone_length_stability(j)["violation_rate"], ground_contact_metrics(j)["ground_penetration"]]


def smooth(j: np.ndarray, window: int, order: int) -> np.ndarray:
    if j.shape[0] < window:
        return j.astype(np.float64)
    return savgol_filter(j.astype(np.float64), window, order, axis=0, mode="interp")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--joints", required=True, type=Path)
    ap.add_argument("--labels", nargs="+", required=True, help="file stems without _rep0.npz; real = real motion")
    ap.add_argument("--filters", nargs="+", default=["5/2", "7/2", "7/3", "9/3"])
    ap.add_argument("--rep", type=int, default=0)
    ap.add_argument("--max-clips", type=int, default=0, help="use only the first N clips (0 = all)")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    filters = [tuple(int(v) for v in f.split("/")) for f in args.filters]
    args.out.mkdir(parents=True, exist_ok=True)

    table, data = [], {}
    for label in args.labels:
        folder = args.joints
        if label == "real" and not (folder / f"real_rep{args.rep}.npz").exists():
            folder = folder.with_name(folder.name + "_gt")        # ground truth: on the data server only
        z = np.load(folder / f"{label}_rep{args.rep}.npz")
        lens = z["m_lens"].astype(int)
        ends = np.cumsum(lens)
        joints, contacts = z["joints"], z["contacts"]
        n = len(lens) if not args.max_clips else min(args.max_clips, len(lens))
        acc = {f: [] for f in [None] + filters}
        moved = {f: [] for f in filters}
        t0 = time.time()
        for i in range(n):
            s = slice(ends[i] - lens[i], ends[i])
            j, c = joints[s], contacts[s]
            acc[None].append(clip_metrics(j, c))
            for f in filters:
                js = smooth(j, *f)
                acc[f].append(clip_metrics(js, c))
                moved[f].append(float(np.linalg.norm(js - j.astype(np.float64), axis=-1).mean()))
            if (i + 1) % 500 == 0:                        # progress, so a long run is not mistaken for a hang
                el = time.time() - t0
                print(f"  {label}: {i + 1}/{n} clips, {el:.0f} s elapsed, about {el / (i + 1) * (n - i - 1):.0f} s left", flush=True)
        base = np.mean(acc[None], axis=0)
        data[label] = {"clips": n, "raw": dict(zip(METRICS, base.tolist()))}
        table.append([label, "none", n, *[f"{v:.4g}" for v in base], ""])
        for f in filters:
            m = np.mean(acc[f], axis=0)
            mm = 1000 * float(np.mean(moved[f]))
            data[label][f"sg{f[0]}_{f[1]}"] = {**dict(zip(METRICS, m.tolist())), "mean_joint_shift_mm": mm}
            table.append([label, f"SG {f[0]}/{f[1]}", n,
                          *[f"{v:.4g} ({100 * (v / b - 1):+.0f}%)" if b else f"{v:.4g}" for v, b in zip(m, base)],
                          f"{mm:.1f}"])
        print(f"{label}: done ({n} clips)", flush=True)
    md = md_table(["joints", "filter", "clips", "jerk (m/s^3)", "foot sliding, CAI (m/s)",
                   "foot sliding, height (m/s)", "bone-length rate", "penetration (m)", "mean joint shift (mm)"], table)
    (args.out / "smooth.md").write_text(md + "\n", encoding="utf-8")
    (args.out / "smooth.json").write_text(json.dumps(data, indent=1), encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
