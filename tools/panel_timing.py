"""How long does the physics panel take per clip on this CPU? (runtime-monitor question)

Times the clip-level panel (haarq.biomech.biomech_report: bone length, joint limits, speed and
acceleration limits, jerk, foot sliding with the model's contacts, height-based sliding, ground
contact) on generated clips from a joints file of eval_biomech.py / mogents_gen.py, single
threaded, after a warm-up. Prints the median and the 90th percentile in ms per clip and per
second of motion. NumPy only, so it runs on the laptop, the Jetson's CPU and the Raspberry Pi.

    python tools/panel_timing.py --joints results/374932/w8a8/joints/FP32_rep0.npz --n 300
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np                                                     # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from haarq.biomech import biomech_report                               # noqa: E402

FPS = 20.0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--joints", required=True, type=Path, help="generated joints (never real motion)")
    ap.add_argument("--n", type=int, default=300, help="clips timed (after 20 warm-up clips)")
    ap.add_argument("--out", type=Path, default=None, help="optional json")
    args = ap.parse_args()
    if args.joints.name.startswith("real") or "joints_gt" in args.joints.parts:
        raise SystemExit("generated motion only")
    z = np.load(args.joints)
    joints, contacts, lens = z["joints"], z["contacts"], z["m_lens"].astype(int)   # read once
    ends = np.cumsum(lens)
    clips = [(joints[e - n:e].astype(np.float64), contacts[e - n:e]) for e, n in zip(ends, lens)]
    clips = clips[:args.n + 20]
    for j, c in clips[:20]:
        biomech_report(j, fps=FPS, contacts=c)
    ms, sec = [], []
    for j, c in clips[20:]:
        t0 = time.perf_counter()
        biomech_report(j, fps=FPS, contacts=c)
        ms.append((time.perf_counter() - t0) * 1e3)
        sec.append(len(j) / FPS)
    ms, sec = np.array(ms), np.array(sec)
    res = {"machine": platform.node(), "cpu": platform.processor() or platform.machine(),
           "python": platform.python_version(), "numpy": np.__version__, "clips": len(ms),
           "ms_per_clip_median": round(float(np.median(ms)), 3),
           "ms_per_clip_p90": round(float(np.percentile(ms, 90)), 3),
           "ms_per_motion_second_median": round(float(np.median(ms / sec)), 3),
           "mean_clip_seconds": round(float(sec.mean()), 2)}
    print(json.dumps(res))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
