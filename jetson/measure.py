"""Run a command on the Jetson while logging tegrastats; report time, power and energy (Phase J1/J2).

    python measure.py --label idle --idle 60 --out ~/phasej            # idle baseline, 60 s
    python measure.py --label fp16 --out ~/phasej --idle-from ~/phasej/idle.json -- \
        python bench_t2m.py --engine ~/onnx_test/denoiser_fp16.engine --pack ~/onnx_test/trt_pack.npz

Read-only with respect to the board: it starts `tegrastats` as the current user and
queries (never sets) the power mode. Everything is written to --out as <label>.json and
<label>.tegrastats.log.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tegra                                                           # noqa: E402


def query(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception as exc:                                           # not installed, or needs root
        return f"unavailable ({exc.__class__.__name__})"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--interval-ms", type=int, default=100)
    ap.add_argument("--idle", type=float, default=0.0, help="record an idle baseline for this many seconds, run nothing")
    ap.add_argument("--idle-from", default="", help="<label>.json of an idle baseline: adds energy above idle")
    ap.add_argument("--settle", type=float, default=3.0, help="seconds of logging before and after the command")
    ap.add_argument("command", nargs=argparse.REMAINDER, help="-- command to measure")
    args = ap.parse_args()
    cmd = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not args.idle and not cmd:
        sys.exit("give --idle SECONDS or a command after --")
    if shutil.which("tegrastats") is None:
        sys.exit("tegrastats not found (this script is for the Jetson)")
    out = Path(os.path.expanduser(args.out))
    out.mkdir(parents=True, exist_ok=True)
    log = out / f"{args.label}.tegrastats.log"
    interval = args.interval_ms / 1000.0

    with open(log, "w") as fh:
        ts = subprocess.Popen(["tegrastats", "--interval", str(args.interval_ms)], stdout=fh, stderr=subprocess.DEVNULL)
        try:
            t_log = time.time()
            time.sleep(args.settle)
            t0 = time.time()
            if args.idle:
                time.sleep(args.idle)
                code = 0
            else:
                code = subprocess.run(cmd).returncode
            t1 = time.time()
            time.sleep(args.settle)
        finally:
            ts.terminate()
            ts.wait(timeout=5)

    samples = tegra.parse_log(log.read_text())
    idle_mw = None
    if args.idle_from:
        idle_mw = json.loads(Path(os.path.expanduser(args.idle_from)).read_text())["power"]["mean_mw"]
    power = tegra.summarise(samples, interval, t0 - t_log, t1 - t_log, idle_mw=idle_mw)
    rails = {r: tegra.summarise(samples, interval, t0 - t_log, t1 - t_log, rail=r)["mean_mw"] for r in samples[0]["rails"]}
    mode = query(["nvpmodel", "-q"])
    result = {"label": args.label, "command": cmd, "returncode": code, "wall_s": t1 - t0,
              "interval_ms": args.interval_ms, "power": power, "rails_mean_mw": rails,
              "power_mode": mode, "kernel": query(["uname", "-r"]), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    (out / f"{args.label}.json").write_text(json.dumps(result, indent=1))
    p = power
    line = (f"[{args.label}] {result['wall_s']:.2f} s  mean {p['mean_mw'] / 1000:.2f} W "
            f"(min {p['min_mw'] / 1000:.2f}, max {p['max_mw'] / 1000:.2f})  energy {p['energy_j']:.1f} J")
    if idle_mw is not None:
        line += f"  above idle {p['energy_above_idle_j']:.1f} J"
    line += (f"  RAM max {p['ram_mb_max']:.0f} MB  GPU {p['gr3d_mean']:.0f}%  temp max {p['temp_max_c']:.1f} C"
             f"  ({p['samples']} samples)  power mode: {mode.splitlines()[0] if mode else 'unknown'}")
    print(line)
    sys.exit(code)


if __name__ == "__main__":
    main()
