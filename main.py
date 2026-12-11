"""Score generated motion with the physics panel of "What FID Misses".

    python main.py --input motion.npy                    # one clip (T, J, 3)
    python main.py --input w4.npz --reference fp32.npz   # paired change against a reference, in %
    python main.py --demo                                # a seeded synthetic clip, no data needed

An ``.npz`` holds one array per clip; with ``--reference`` both files must hold the same clip names.
Means are taken over clips and the change is the ratio of means minus one, as in the paper.
Joint positions are in HumanML3D's joint order (22 joints, metres) or KIT-ML's (21 joints, dataset
units, converted to metres).
"""
import argparse
import json
from pathlib import Path

import numpy as np

from haarq.biomech import biomech_report
from haarq.data import synthetic_motion
from haarq.skeletons import SPECS

PANEL = {
    "bls_violation_rate": "bone-length violation rate",
    "avg_jerk": "average jerk (m/s^3)",
    "foot_sliding": "foot sliding, contact-based (m/s)",
    "foot_sliding_h": "foot sliding, height-based (m/s)",
    "ground_penetration": "ground penetration (m)",
}


def load_clips(path: Path) -> dict:
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
    return {path.stem: np.load(path, allow_pickle=False)}


def check(name: str, j: np.ndarray, spec) -> None:
    if j.ndim != 3 or j.shape[1:] != (spec.num_joints, 3) or len(j) < 4:
        raise SystemExit(f"{name}: expected (T >= 4, {spec.num_joints}, 3), got {j.shape}")
    if not np.isfinite(j).all():
        raise SystemExit(f"{name}: joint positions must be finite")


def panel(clips: dict, spec) -> dict:
    rows = []
    for name, j in clips.items():
        check(name, j, spec)
        rows.append(biomech_report(j, spec=spec))
    return {k: float(np.nanmean([r[k] for r in rows])) for k in rows[0]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--input", type=Path, help="generated joints: .npy (one clip) or .npz (one array per clip)")
    src.add_argument("--demo", action="store_true", help="score a seeded synthetic HumanML3D clip")
    ap.add_argument("--reference", type=Path, help="joints of the reference configuration for the same clips")
    ap.add_argument("--dataset", choices=sorted(SPECS), default="hml3d")
    ap.add_argument("--output", type=Path, help="also write the report as JSON")
    args = ap.parse_args()
    spec = SPECS[args.dataset]

    if args.demo:
        if args.dataset != "hml3d":
            ap.error("--demo uses the HumanML3D skeleton")
        clips = {"synthetic_demo": synthetic_motion(seed=0)}
    else:
        clips = load_clips(args.input)
    report = {"dataset": spec.name, "clips": len(clips), "panel": panel(clips, spec)}

    if args.reference:
        ref = load_clips(args.reference)
        if set(ref) != set(clips):
            raise SystemExit("--reference must hold the same clip names as --input")
        report["reference"] = panel({k: ref[k] for k in clips}, spec)
        report["change_percent"] = {
            k: 100.0 * (report["panel"][k] / report["reference"][k] - 1.0) if report["reference"][k] else None
            for k in PANEL}

    for k, label in PANEL.items():
        line = f"{label:38s} {report['panel'][k]:.4f}"
        if args.reference and report["change_percent"][k] is not None:
            line += f"   ({report['change_percent'][k]:+.1f}% against the reference)"
        print(line)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
