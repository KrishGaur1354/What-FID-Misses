"""Scale-invariant smoothness of generated motion: LDLJ and SPARC (Balasubramanian et al. 2015).

Reads generated joints saved by ``eval_biomech.py --save-joints`` (``<label>_rep0.npz``) and,
for every clip and joint, computes from the joint's speed profile
  LDLJ   log dimensionless jerk, -ln( T^3 / v_peak^2 * integral |jerk|^2 dt )   (higher = smoother)
  SPARC  spectral arc length of the speed profile (fc 10 Hz, amplitude threshold 0.05) (higher = smoother)
Joints whose peak speed is below --min-peak (m/s) are skipped (the measures divide by peak speed);
a clip's value is the mean over the remaining joints. Labels are paired clip by clip against the
first one, with bootstrap 95% intervals over clips. Generated motion only: ground truth stays on the data server.

    python tools/smoothness.py --joints results/374932/w8a8/joints \
        --labels FP32 W8A32 W8A8_step --out results/374932/smoothness
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

FPS = 20.0


def ldlj(pos: np.ndarray, fs: float = FPS) -> float:
    """pos (T, 3) of one joint. Dimensionless jerk from the vector jerk, normalised by the
    duration and the peak speed."""
    dt = 1.0 / fs
    vel = np.gradient(pos, dt, axis=0)
    jerk = np.gradient(np.gradient(vel, dt, axis=0), dt, axis=0)
    T = (len(pos) - 1) * dt
    vpeak = np.linalg.norm(vel, axis=1).max()
    dlj = T ** 3 / vpeak ** 2 * np.sum(np.sum(jerk ** 2, axis=1)) * dt
    return float(-np.log(dlj))


def sparc(speed: np.ndarray, fs: float = FPS, padlevel: int = 4, fc: float = 10.0, amp_th: float = 0.05) -> float:
    """Spectral arc length of a speed profile (reference implementation of Balasubramanian et al.)."""
    nfft = int(2 ** (np.ceil(np.log2(len(speed))) + padlevel))
    f = np.arange(0, fs, fs / nfft)
    mf = np.abs(np.fft.fft(speed, nfft))
    mf = mf / mf.max()
    sel = f <= fc
    f, mf = f[sel], mf[sel]
    inx = np.nonzero(mf >= amp_th)[0]
    f, mf = f[inx[0]:inx[-1] + 1], mf[inx[0]:inx[-1] + 1]
    if len(f) < 2:
        return 0.0
    return float(-np.sum(np.sqrt((np.diff(f) / (f[-1] - f[0])) ** 2 + np.diff(mf) ** 2)))


def clip_measures(j: np.ndarray, min_peak: float) -> tuple:
    """j (T, 22, 3) -> (LDLJ, SPARC) averaged over joints that move."""
    j = j.astype(np.float64)
    speed = np.linalg.norm(np.gradient(j, 1.0 / FPS, axis=0), axis=-1)          # (T, 22)
    keep = np.nonzero(speed.max(0) >= min_peak)[0]
    if len(keep) == 0 or len(j) < 8:
        return np.nan, np.nan
    return (float(np.mean([ldlj(j[:, k]) for k in keep])),
            float(np.mean([sparc(speed[:, k]) for k in keep])))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--joints", required=True, type=Path)
    ap.add_argument("--labels", nargs="+", required=True, help="file stems without _rep0.npz; the first is the reference")
    ap.add_argument("--max-clips", type=int, default=0)
    ap.add_argument("--min-peak", type=float, default=0.05)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    per = {}
    for label in args.labels:
        if label.startswith("real"):
            raise SystemExit("ground-truth joints are not processed here (they stay on the data server)")
        z = np.load(args.joints / f"{label}_rep0.npz")
        lens, joints, names = z["m_lens"].astype(int), z["joints"], z["names"]                # read once
        ends = np.cumsum(lens)
        n = min(args.max_clips, len(lens)) if args.max_clips else len(lens)
        vals, t0 = np.full((n, 2), np.nan), time.time()
        for i in range(n):
            vals[i] = clip_measures(joints[ends[i] - lens[i]:ends[i]], args.min_peak)
            if (i + 1) % 1000 == 0:
                el = time.time() - t0
                print(f"  {label}: {i + 1}/{n} clips, {el:.0f} s, about {el / (i + 1) * (n - i - 1):.0f} s left", flush=True)
        per[label] = (names[:n], vals)
        print(f"{label}: {n} clips in {time.time() - t0:.0f} s", flush=True)
    ref = args.labels[0]
    rng = np.random.default_rng(0)
    res, lines = {}, []
    for label in args.labels:
        a, b = per[ref][1], per[label][1]
        ok = np.isfinite(a).all(1) & np.isfinite(b).all(1)
        row = {"clips": int(ok.sum())}
        for k, name in enumerate(("LDLJ", "SPARC")):
            d = b[ok, k] - a[ok, k]
            ix = rng.integers(0, len(d), (2000, len(d)))
            boot = d[ix].mean(1)
            row[name] = float(b[ok, k].mean())
            row[f"{name}_diff_vs_{ref}"] = [float(d.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
        res[label] = row
        lines.append(f"| {label} | {row['clips']} | {row['LDLJ']:.3f} | {row['LDLJ_diff_vs_' + ref][0]:+.3f} "
                     f"[{row['LDLJ_diff_vs_' + ref][1]:+.3f}, {row['LDLJ_diff_vs_' + ref][2]:+.3f}] | {row['SPARC']:.3f} | "
                     f"{row['SPARC_diff_vs_' + ref][0]:+.3f} [{row['SPARC_diff_vs_' + ref][1]:+.3f}, {row['SPARC_diff_vs_' + ref][2]:+.3f}] |")
    md = ("| joints | clips | LDLJ | vs " + ref + " | SPARC | vs " + ref + " |\n|---|---|---|---|---|---|\n" + "\n".join(lines))
    (args.out / "smoothness.md").write_text(md + "\n", encoding="utf-8")
    (args.out / "smoothness.json").write_text(json.dumps({"min_peak": args.min_peak, "fps": FPS, "results": res}, indent=1), encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
