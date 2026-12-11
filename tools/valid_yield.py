"""Valid-motion yield and energy per physically valid motion.

A clip is valid when every panel measure is at or below its threshold. Thresholds come from the
distribution of REAL motion (percentiles over clips), so they are computed on the data server and only the
thresholds (statistics) leave it:

    1. the data server (compute node): thresholds from real motion of the same split
         python tools/valid_yield.py thresholds --allow-real \
             --joints $OUT/joints_gt/real_rep0.npz --out $OUT/valid_thresholds.json
    2. laptop: yield of generated sets, with the sensitivity to the percentile, and Joules per
       valid motion when the energy per motion of a set is given
         python tools/valid_yield.py yield --thresholds .../valid_thresholds.json \
             --set fp32=...npz --set fp16_g1=...npz --energy fp32=2.833 --energy fp16_g1=1.491 \
             --out results/valid_yield/jetson

Measures (haarq.biomech, per clip): bone-length violation rate, average jerk, contact-based and
height-based foot sliding, ground penetration. Real HumanML3D motion has bone-length violations
and penetration of essentially zero (fixed skeleton, floor-aligned), so their real-motion
percentiles are degenerate (0): `thresholds` flags them, and `yield` then needs an absolute
tolerance for them (--abs name=value) or leaves them out (--drop name).
Tolerances fixed on 2026-11-01, before any yield was computed: --abs bls_violation_rate=0.25
--abs ground_penetration=0.005 (metres).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from haarq.biomech import biomech_report                               # noqa: E402

MEASURES = ("bls_violation_rate", "avg_jerk", "foot_sliding", "foot_sliding_h", "ground_penetration")
PCTS = (90, 95, 99)


def clip_table(path: Path, fps: float, max_clips: int = 0, frames: int = 0) -> tuple:
    z = np.load(path)
    joints, contacts, lens = z["joints"], z["contacts"], z["m_lens"].astype(int)   # read once
    names = [str(n) for n in z["names"]]
    ends = np.cumsum(lens)
    keep = [k for k in range(len(lens)) if not frames or lens[k] == frames]
    if max_clips:
        keep = keep[:max_clips]
    rows = np.zeros((len(keep), len(MEASURES)))
    for i, k in enumerate(keep):
        e, L = ends[k], lens[k]
        r = biomech_report(joints[e - L:e].astype(np.float64), fps=fps, contacts=contacts[e - L:e])
        rows[i] = [r[m] for m in MEASURES]
    return [names[k] for k in keep], rows


def cmd_thresholds(args) -> None:
    if (args.joints.name.startswith("real") or "joints_gt" in args.joints.parts) and not args.allow_real:
        raise SystemExit("real motion: run on the data server with --allow-real; only the thresholds leave it")
    _, rows = clip_table(args.joints, args.fps, args.max_clips, args.frames)
    out = {"source": args.joints.name, "clips": len(rows), "frames": args.frames or "all", "fps": args.fps,
           "percentiles": {}, "degenerate": []}
    for j, m in enumerate(MEASURES):
        out["percentiles"][m] = {str(p): float(np.percentile(rows[:, j], p)) for p in PCTS}
        out["percentiles"][m]["mean"] = float(rows[:, j].mean())
        if out["percentiles"][m]["99"] <= 1e-9:
            out["degenerate"].append(m)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def boot(valid: np.ndarray, n: int = 2000, seed: int = 0) -> list:
    idx = np.random.default_rng(seed).integers(0, len(valid), (n, len(valid)))
    m = valid[idx].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def cmd_yield(args) -> None:
    th = json.loads(args.thresholds.read_text())
    absolute = dict((k, float(v)) for k, v in (s.split("=") for s in args.abs))
    energy = dict((k, float(v)) for k, v in (s.split("=") for s in args.energy))
    use = [m for m in MEASURES if m not in args.drop]
    for m in th["degenerate"]:
        if m in use and m not in absolute:
            raise SystemExit(f"{m}: real-motion percentiles are 0; give --abs {m}=VALUE or --drop {m}")
    tables = {}
    for spec in args.set:
        label, path = spec.split("=", 1)
        if label.lower().startswith("real"):
            raise SystemExit("generated sets only on this machine")
        tables[label] = clip_table(Path(path), args.fps, args.max_clips)
    out = {"thresholds_from": th["source"], "absolute": absolute, "measures": use, "sets": {}}
    valid_at = {}
    for label, (names, rows) in tables.items():
        res = {"clips": len(names)}
        for p in PCTS:
            lim = np.array([absolute.get(m, th["percentiles"][m][str(p)]) for m in use])
            sub = rows[:, [MEASURES.index(m) for m in use]]
            ok = sub <= lim
            valid = ok.all(1).astype(float)
            valid_at[(label, p)] = valid
            r = {"yield": float(valid.mean()), "ci95": boot(valid),
                 "pass_rate_by_measure": {m: float(ok[:, i].mean()) for i, m in enumerate(use)}}
            if label in energy:
                r["joules_per_valid_motion"] = energy[label] / max(valid.mean(), 1e-9)
            res[f"p{p}"] = r
        out["sets"][label] = res
        line = "  ".join(f"p{p}: {res[f'p{p}']['yield']:.3f}" for p in PCTS)
        jl = "  ".join(f"{res[f'p{p}'].get('joules_per_valid_motion', float('nan')):.3f} J" for p in PCTS) if label in energy else ""
        print(f"{label:16s} yield {line}   {jl}")
    for spec in args.retry:                    # flag and retry: clips failing under FIRST are re-run with SECOND
        first, second = spec.split(":")
        if tables[first][0] != tables[second][0]:
            raise SystemExit(f"retry {spec}: the two sets hold different clips")
        res = {}
        for p in PCTS:
            v1, v2 = valid_at[(first, p)], valid_at[(second, p)]
            valid = np.maximum(v1, (1 - v1) * v2)
            r = {"yield": float(valid.mean()), "ci95": boot(valid), "retried": float(1 - v1.mean())}
            if first in energy and second in energy:
                r["joules_per_motion"] = energy[first] + (1 - v1.mean()) * energy[second]
                r["joules_per_valid_motion"] = r["joules_per_motion"] / max(valid.mean(), 1e-9)
            res[f"p{p}"] = r
        out["sets"][f"retry_{first}_then_{second}"] = res
        print(f"retry {first}->{second}: " + "  ".join(
            f"p{p}: yield {res[f'p{p}']['yield']:.3f}, retried {res[f'p{p}']['retried']:.3f}"
            + (f", {res[f'p{p}']['joules_per_motion']:.3f} J/motion" if 'joules_per_motion' in res[f'p{p}'] else "")
            for p in PCTS))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "valid_yield.json").write_text(json.dumps(out, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("thresholds")
    a.add_argument("--joints", required=True, type=Path)
    a.add_argument("--allow-real", action="store_true")
    a.add_argument("--frames", type=int, default=0, help="only clips of exactly this many frames (196: the Jetson set)")
    a.add_argument("--out", required=True, type=Path)
    b = sub.add_parser("yield")
    b.add_argument("--thresholds", required=True, type=Path)
    b.add_argument("--set", action="append", required=True, metavar="LABEL=NPZ")
    b.add_argument("--energy", action="append", default=[], metavar="LABEL=JOULES")
    b.add_argument("--abs", action="append", default=[], metavar="MEASURE=VALUE")
    b.add_argument("--drop", action="append", default=[], metavar="MEASURE")
    b.add_argument("--retry", action="append", default=[], metavar="FIRST:SECOND",
                   help="flag and retry: clips invalid under FIRST are regenerated with SECOND (same clips)")
    b.add_argument("--out", required=True, type=Path)
    for p in (a, b):
        p.add_argument("--fps", type=float, default=20.0)
        p.add_argument("--max-clips", type=int, default=0)
    args = ap.parse_args()
    {"thresholds": cmd_thresholds, "yield": cmd_yield}[args.cmd](args)


if __name__ == "__main__":
    main()
