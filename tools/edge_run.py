"""Light-T2M motions on a CPU edge board (Raspberry Pi 4 / 5) with ONNX Runtime: numpy and
onnxruntime only, no torch, no diffusers.

The sampler is the precomputed UniPC of ``trt_check.FixedUniPC``: every step is
x_{k+1} = A[k+1] x0 + sum_j G[k+1, j] d_j, with d_j the guided sample prediction of step j.
``A``, ``G``, the timesteps and the start-noise scale are written into the pack on the laptop
(``ort_int8.py edge-pack``), so the board only runs the network and a few multiply-adds.

    # on the board, in a folder with the .onnx graphs and the pack
    python edge_run.py gen   --onnx denoiser_fixed.onnx --pack edge_pack_n20.npz --n 3 --out fp32_n3.npz
    python edge_run.py bench --onnx denoiser_fixed.onnx --pack edge_pack_n20.npz \
        --step-onnx 0=int8_step_s0.onnx ... --guidance-off-last 1 --rounds 3 --motions 5 --cooldown 30

``bench`` prints the wall-clock start and end of every phase (load, idle baseline, rounds), so
a logging USB power meter can be aligned with it afterwards; it records the CPU temperature
and clock at each round where the board exposes them.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import time
from pathlib import Path

import numpy as np


def session(path: str, threads: int):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if threads:
        so.intra_op_num_threads = threads
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def load_pack(path: str) -> dict:
    z = np.load(path, allow_pickle=False)
    pk = {k: z[k] for k in z.files}                              # read every array once
    for k in ("sampler_A", "sampler_G", "sampler_timesteps", "sampler_init_sigma"):
        if k not in pk:
            raise SystemExit(f"{path} has no {k}: make it with `ort_int8.py edge-pack` on the laptop")
    return pk


def nets(args) -> tuple:
    main = session(args.onnx, args.threads)
    per_step, by_path = {}, {}
    for spec in args.step_onnx:                                   # STEP=graph.onnx, 0 = first step
        s, _, path = spec.partition("=")
        if path not in by_path:                                   # one session per file (a graph shared by steps)
            by_path[path] = session(path, args.threads)
        per_step[int(s)] = by_path[path]
    return main, per_step


def motion(pk: dict, i: int, main, per_step: dict, scales: dict) -> np.ndarray:
    """One motion (frames, 263) in the model's normalised features, as ``FixedUniPC.run``."""
    A, G = pk["sampler_A"], pk["sampler_G"]
    te = np.stack([pk["cond"][i], pk["uncond"]]).astype(np.float32)
    x0 = (pk["noise"][i:i + 1].astype(np.float32) * np.float32(pk["sampler_init_sigma"])).astype(np.float32)
    x, ds = x0, []
    for k, t in enumerate(pk["sampler_timesteps"]):
        g = np.float32(scales.get(k, float(pk["guidance_scale"])))
        feed = {"x": np.repeat(x, 2, axis=0), "t": np.full(2, int(t), np.int64), "text_emb": te}
        out = per_step.get(k, main).run(None, feed)[0]
        cond, uncond = out[:1], out[1:]
        ds.append((uncond + g * (cond - uncond)).astype(np.float32))
        x = np.float32(A[k + 1]) * x0
        for j in range(k + 1):
            x = (x + np.float32(G[k + 1, j]) * ds[j]).astype(np.float32)
    return x[0]


def gen(args) -> None:
    pk = load_pack(args.pack)
    main, per_step = nets(args)
    steps = len(pk["sampler_timesteps"])
    scales = {s: 1.0 for s in range(steps - args.guidance_off_last, steps)}
    n = args.n or len(pk["names"])
    out = np.zeros((n,) + pk["noise"].shape[1:], np.float32)
    t0 = time.time()
    for i in range(n):
        out[i] = motion(pk, i, main, per_step, scales)
        print(f"  {i + 1}/{n} clips, {time.time() - t0:.0f} s", flush=True)
    np.savez_compressed(args.out, motion=out, names=pk["names"][:n], onnx=args.onnx,
                        step_onnx=np.asarray(args.step_onnx), guidance_off_last=args.guidance_off_last)
    print(f"{n} motions in {time.time() - t0:.0f} s; wrote {args.out}")


def _read(path: str):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def board_state() -> dict:
    temp = _read("/sys/class/thermal/thermal_zone0/temp")
    freq = _read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq")
    return {"temp_c": int(temp) / 1000 if temp else None, "cpu0_mhz": int(freq) / 1000 if freq else None}


def stamp(label: str) -> float:
    t = time.time()
    print(f"[{time.strftime('%H:%M:%S', time.localtime(t))}.{int(t % 1 * 1000):03d}] {label}", flush=True)
    return t


def bench(args) -> None:
    pk = load_pack(args.pack)
    steps = len(pk["sampler_timesteps"])
    scales = {s: 1.0 for s in range(steps - args.guidance_off_last, steps)}
    phases = {"load_start": stamp("load start")}
    main, per_step = nets(args)
    phases["load_end"] = stamp("load end")
    if args.idle:                                                 # power baseline: graphs loaded, nothing running
        phases["idle_start"] = stamp(f"idle {args.idle} s (baseline for energy)")
        time.sleep(args.idle)
        phases["idle_end"] = stamp("idle end")
    for i in range(args.warmup):
        motion(pk, i % len(pk["names"]), main, per_step, scales)
    rounds = []
    for r in range(args.rounds):
        if r and args.cooldown:
            time.sleep(args.cooldown)
        before = board_state()
        start = stamp(f"round {r + 1} start")
        times = []
        for m in range(args.motions):
            t0 = time.perf_counter()
            motion(pk, m % len(pk["names"]), main, per_step, scales)
            times.append((time.perf_counter() - t0) * 1000)
        end = stamp(f"round {r + 1} end")
        rounds.append({"start": start, "end": end, "ms_per_motion": times,
                       "median_ms": statistics.median(times), "before": before, "after": board_state()})
        print(f"  round {r + 1}: median {statistics.median(times):.0f} ms per motion, "
              f"{rounds[-1]['before']} -> {rounds[-1]['after']}", flush=True)
    import onnxruntime as ort
    res = {"onnx": args.onnx, "step_onnx": args.step_onnx, "guidance_off_last": args.guidance_off_last,
           "threads": args.threads, "motions_per_round": args.motions, "rounds": rounds, "phases": phases,
           "median_of_round_medians_ms": statistics.median(r["median_ms"] for r in rounds),
           "machine": f"{platform.machine()} {_read('/proc/device-tree/model') or platform.platform()}",
           "onnxruntime": ort.__version__, "cpus": os.cpu_count()}
    print(json.dumps({k: res[k] for k in ("median_of_round_medians_ms", "machine", "onnxruntime", "threads")}, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("gen", "bench"):
        p = sub.add_parser(name)
        p.add_argument("--onnx", required=True, help="graph for every step without its own")
        p.add_argument("--step-onnx", action="append", default=[], help="STEP=graph.onnx (0 = first step), repeatable")
        p.add_argument("--pack", required=True)
        p.add_argument("--guidance-off-last", type=int, default=0)
        p.add_argument("--threads", type=int, default=4)
        p.add_argument("--out", default="")
        if name == "gen":
            p.add_argument("--n", type=int, default=0)
        else:
            p.add_argument("--rounds", type=int, default=3)
            p.add_argument("--motions", type=int, default=5)
            p.add_argument("--warmup", type=int, default=1)
            p.add_argument("--cooldown", type=float, default=30, help="seconds between rounds")
            p.add_argument("--idle", type=float, default=0, help="seconds of idle after loading, for the power baseline")
    args = ap.parse_args()
    {"gen": gen, "bench": bench}[args.cmd](args)


if __name__ == "__main__":
    main()
