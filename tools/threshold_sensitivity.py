"""Threshold sensitivity of the physics panel (plan addition 2): do the conclusions about the
quantized configurations change when the thresholds of the threshold-based measures change?

Reads generated joints saved by ``eval_biomech.py --save-joints`` (``<label>_rep0.npz``) and,
for every clip, computes each threshold-based measure at the panel's threshold (listed first)
and at a lower and a higher one:

  bone       bone-length violation rate: (frame, bone) pairs more than tau from the clip's
             mean length; tau = 5%, 3%, 10%
  fs_speed   foot sliding (CAI eq. 11, m/s) with speed-based contacts: the model's own
             contact labels (the panel), or HumanML3D's foot_detect on the joints with
             feet_thre = 0.001, 0.002, 0.004 m^2 per frame
  fs_height  foot sliding with height-based contacts below 5, 3, 8 cm
  skating    BioVAE's skating ratio: foot below 5, 3, 8 cm at 0.5 m/s, and at 5 cm with
             0.3 and 0.7 m/s

Every label is paired clip by clip with the first (the reference: same replication, eval
seed and clips), as the percent change of the mean with a bootstrap 95% interval
(``haarq.stats.effect_vs_base``). For each measure the summary says whether every label's
change keeps its direction at all thresholds and gives the rank correlation (Kendall tau)
of the labels' changes between the panel's threshold and each other one.

Generated motion only: files named real* are refused (ground truth stays on the data server).

    python tools/threshold_sensitivity.py --joints results/374932/w8a8/joints \
        --labels FP32 W8A32 W8A8_step --out results/threshold_sensitivity/374932
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.stats import kendalltau

HERE = Path(__file__).resolve().parents[1]           # 
sys.path.insert(0, str(HERE))
from haarq.biomech import CONTACT_JOINTS, bone_edges  # noqa: E402
from haarq.stats import effect_vs_base               # noqa: E402

FPS = 20.0
FEET = (10, 11)
# measure -> [(column, threshold label)], the panel's threshold first
MEASURES = {
    "bone": [("bone@5%", "5%"), ("bone@3%", "3%"), ("bone@10%", "10%")],
    "fs_speed": [("fs_speed@model", "model labels"), ("fs_speed@0.001", "0.001"),
                 ("fs_speed@0.002", "0.002"), ("fs_speed@0.004", "0.004")],
    "fs_height": [("fs_height@5cm", "5 cm"), ("fs_height@3cm", "3 cm"), ("fs_height@8cm", "8 cm")],
    "skating": [("skating@5cm,0.5", "5 cm, 0.5 m/s"), ("skating@3cm,0.5", "3 cm, 0.5 m/s"),
                ("skating@8cm,0.5", "8 cm, 0.5 m/s"), ("skating@5cm,0.3", "5 cm, 0.3 m/s"),
                ("skating@5cm,0.7", "5 cm, 0.7 m/s")],
}
COLUMNS = [c for m in MEASURES.values() for c, _ in m]
_EDGES = bone_edges()
_PAR = [p for p, _ in _EDGES]
_CHI = [c for _, c in _EDGES]


def clip_measures(x: np.ndarray, contacts: np.ndarray) -> dict:
    """x (T, 22, 3) metres, contacts (T, 4) the model's labels for CONTACT_JOINTS."""
    T = len(x)
    if T < 4:
        return {c: float("nan") for c in COLUMNS}
    out = {}
    L = np.linalg.norm(x[:, _CHI] - x[:, _PAR], axis=-1)                     # (T, 21)
    mean = L.mean(0)
    rel = np.abs(L - mean) / np.maximum(mean, 1e-8)
    for tau, lab in ((0.05, "5%"), (0.03, "3%"), (0.10, "10%")):
        out[f"bone@{lab}"] = float((rel > tau).mean())

    p = x[:, list(CONTACT_JOINTS)]                                          # (T, 4, 3)
    d = np.diff(p, axis=0)
    d2 = (d ** 2).sum(-1)                                                   # (T-1, 4)
    step = np.linalg.norm(d[..., [0, 2]], axis=-1)

    def fs(c):
        return float((c * step).sum() / T * FPS)
    out["fs_speed@model"] = fs(contacts[:T - 1].astype(np.float64))
    for thre in (0.001, 0.002, 0.004):
        out[f"fs_speed@{thre}"] = fs((d2 < thre).astype(np.float64))
    for h, lab in ((0.05, "5cm"), (0.03, "3cm"), (0.08, "8cm")):
        low = p[..., 1] < h
        out[f"fs_height@{lab}"] = fs((low[:-1] & low[1:]).astype(np.float64))

    feet = x[:, list(FEET)]
    vel = np.linalg.norm(np.diff(feet[..., [0, 2]], axis=0), axis=-1) * FPS  # (T-1, 2)
    vel_avg = uniform_filter1d(vel, axis=0, size=5, mode="constant", origin=0)
    hf = feet[..., 1]
    for h, v, lab in ((0.05, 0.5, "5cm,0.5"), (0.03, 0.5, "3cm,0.5"), (0.08, 0.5, "8cm,0.5"),
                      (0.05, 0.3, "5cm,0.3"), (0.05, 0.7, "5cm,0.7")):
        s = (hf[:-1] < h) & (hf[1:] < h) & (vel > v) & (vel_avg > v)
        out[f"skating@{lab}"] = float((s[:, 0] | s[:, 1]).sum() / (T - 1))
    return out


def check_against_panel(x: np.ndarray, contacts: np.ndarray) -> None:
    """The panel's thresholds must reproduce haarq.biomech exactly."""
    from haarq.biomech import (biovae_metrics, bone_length_stability, foot_sliding,
                               foot_sliding_height)
    m = clip_measures(x, contacts)
    ref = {"bone@5%": bone_length_stability(x)["violation_rate"],
           "fs_speed@model": foot_sliding(x, contacts=contacts),
           "fs_speed@0.002": foot_sliding(x),
           "fs_height@5cm": foot_sliding_height(x),
           "skating@5cm,0.5": biovae_metrics(x)["skating"]}
    for k, v in ref.items():
        if not np.isclose(m[k], v, rtol=1e-9, atol=1e-12):
            raise SystemExit(f"{k}: {m[k]} here, {v} in haarq.biomech")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--joints", required=True, type=Path)
    ap.add_argument("--labels", nargs="+", required=True,
                    help="file stems without _rep0.npz; the first is the reference")
    ap.add_argument("--max-clips", type=int, default=0)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    per, ref_key = {}, None
    for label in args.labels:
        if label.lower().startswith("real") or args.joints.name.endswith("_gt"):
            raise SystemExit("ground-truth joints are not processed here (they stay on the data server)")
        z = np.load(args.joints / f"{label}_rep0.npz")
        lens, joints, contacts, names = (z["m_lens"].astype(int), z["joints"], z["contacts"],
                                         z["names"])                        # read once
        key = (tuple(lens), tuple(names))
        if ref_key is None:
            ref_key = key
        elif key != ref_key:
            raise SystemExit(f"{label}: clips or lengths differ from {args.labels[0]}; not paired")
        ends = np.cumsum(lens)
        n = min(args.max_clips, len(lens)) if args.max_clips else len(lens)
        vals, t0 = np.full((n, len(COLUMNS)), np.nan), time.time()
        for i in range(n):
            a, b = ends[i] - lens[i], ends[i]
            x = joints[a:b].astype(np.float64)
            if i < 3:
                check_against_panel(x, contacts[a:b])
            m = clip_measures(x, contacts[a:b])
            vals[i] = [m[c] for c in COLUMNS]
            if (i + 1) % 1000 == 0:
                el = time.time() - t0
                print(f"  {label}: {i + 1}/{n} clips, {el:.0f} s, about {el / (i + 1) * (n - i - 1):.0f} s left",
                      flush=True)
        per[label] = vals
        el = time.time() - t0
        print(f"{label}: {n} clips in {el:.1f} s ({1000 * el / n:.2f} ms per clip)", flush=True)

    ref = args.labels[0]
    others = args.labels[1:]
    res = {"reference": ref, "n_clips": int(len(per[ref])), "joints": str(args.joints),
           "measures": {}}
    md = [f"Reference {ref}, {len(per[ref])} clips; percent change of the mean vs {ref} [95% CI].", ""]
    for meas, cols in MEASURES.items():
        r = {"thresholds": {}, "mean": {}}
        for c, lab in cols:
            k = COLUMNS.index(c)
            r["mean"][lab] = {l: float(np.nanmean(per[l][:, k])) for l in args.labels}
            r["thresholds"][lab] = {}
            for l in others:
                e = effect_vs_base(per[ref][:, k], per[l][:, k])
                r["thresholds"][lab][l] = {"pct": e.pct, "lo": e.pct_lo, "hi": e.pct_hi, "delta": e.delta}
        labs = [lab for _, lab in cols]
        signs = {l: sorted({int(np.sign(r["thresholds"][t][l]["pct"])) for t in labs}) for l in others}
        r["same_direction"] = {l: len(s) == 1 for l, s in signs.items()}
        # labels whose interval excludes 0 at the panel's threshold but not at some other one
        sig = {l: [t for t in labs if not (r["thresholds"][t][l]["lo"] <= 0 <= r["thresholds"][t][l]["hi"])]
               for l in others}
        r["significant_at"] = sig
        if len(others) >= 3:
            base = [r["thresholds"][labs[0]][l]["pct"] for l in others]
            r["kendall_tau_vs_panel"] = {t: float(kendalltau(base, [r["thresholds"][t][l]["pct"] for l in others])[0])
                                         for t in labs[1:]}
        res["measures"][meas] = r

        md += [f"**{meas}**", "", "| label | " + " | ".join(labs) + " | same direction |",
               "|---" * (len(labs) + 2) + "|"]
        md.append(f"| {ref} (mean) | " + " | ".join(f"{r['mean'][t][ref]:.4g}" for t in labs) + " | |")
        for l in others:
            cells = [f"{r['thresholds'][t][l]['pct']:+.1f} [{r['thresholds'][t][l]['lo']:+.1f}, "
                     f"{r['thresholds'][t][l]['hi']:+.1f}]" for t in labs]
            md.append(f"| {l} | " + " | ".join(cells) + f" | {'yes' if r['same_direction'][l] else 'NO'} |")
        if "kendall_tau_vs_panel" in r:
            md += ["", "Kendall tau of the labels' changes, panel threshold vs: " +
                   ", ".join(f"{t} {v:.2f}" for t, v in r["kendall_tau_vs_panel"].items())]
        md.append("")
    (args.out / "threshold_sensitivity.md").write_text("\n".join(md), encoding="utf-8")
    (args.out / "threshold_sensitivity.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
