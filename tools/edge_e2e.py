"""End-to-end Light-T2M on a CPU board: text encoder + sampler, peak RSS, thread settings, sustained runs.

Builds on ``edge_run.py`` (imported unchanged, so the reported sessions' code path is untouched). The text encoder
is ``clip_text.onnx`` (CLIP ViT-B/32 text tower, ``clip_export.py``); token IDs come from the laptop
(``e2e_tokens.npz``), so the timed path is the encoder's forward pass plus the 10-step sampler. As a deployment would,
the unconditional embedding (the empty prompt) is computed once at load; the conditional one for every motion.

    python edge_e2e.py check-text --text-onnx clip_text.onnx --tokens e2e_tokens.npz
    python edge_e2e.py bench --onnx denoiser_lean.onnx --pack edge_pack_n20.npz --text-onnx clip_text.onnx \
        --tokens e2e_tokens.npz --threads 4 --rounds 1 --motions 20 --warmup 2 --idle 60 --out x.json
    python edge_e2e.py bench --onnx denoiser_lean.onnx --pack edge_pack_n20.npz --threads 1 ...   (no text encoder)
    python edge_e2e.py sustained --onnx denoiser_lean.onnx --pack edge_pack_n20.npz --duration 1500 --out s.json

Real-time factor = seconds of motion generated / seconds of compute (motion length = pack frames / 20 fps).
Peak RSS = the process's maximum resident set size (getrusage), after loading and at the end.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import edge_run as er                                             # noqa: E402

FPS = 20


def peak_rss_mib() -> float | None:
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024      # KiB on Linux
    except ImportError:
        return None


def throttled() -> str:
    try:
        return subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "throttled=unknown"


def load_tokens(path: str) -> dict:
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


def check_text(args) -> None:
    tk = load_tokens(args.tokens)
    s = er.session(args.text_onnx, args.threads)
    out = np.concatenate([s.run(None, {"tokens": tk["tokens"][i:i + 1]})[0] for i in range(len(tk["tokens"]))])
    rel = float(np.linalg.norm(out - tk["ref_emb"]) / np.linalg.norm(tk["ref_emb"]))
    e = s.run(None, {"tokens": tk["empty_tokens"]})[0]
    print(f"text encoder vs laptop PyTorch: relative {rel:.2e}, max abs {np.abs(out - tk['ref_emb']).max():.2e}; "
          f"empty prompt max abs {np.abs(e - tk['ref_empty']).max():.2e}")
    if args.out:
        Path(args.out).write_text(json.dumps({"text_onnx": args.text_onnx, "rel_error": rel,
                                              "max_abs": float(np.abs(out - tk["ref_emb"]).max()),
                                              "empty_max_abs": float(np.abs(e - tk["ref_empty"]).max()),
                                              "empty_rel_error": float(np.linalg.norm(e - tk["ref_empty"])
                                                                       / np.linalg.norm(tk["ref_empty"])),
                                              "prompts": int(len(out))}, indent=1))
    if rel > args.max_rel:
        raise SystemExit("text encoder differs from the laptop reference")


def bench(args) -> None:
    pk = er.load_pack(args.pack)
    steps = len(pk["sampler_timesteps"])
    scales = {s: 1.0 for s in range(steps - args.guidance_off_last, steps)}
    motion_s = float(pk["noise"].shape[1]) / FPS
    phases = {"load_start": er.stamp("load start")}
    main, per_step = er.nets(args)
    text = tk = None
    if args.text_onnx:
        text, tk = er.session(args.text_onnx, args.threads), load_tokens(args.tokens)
        pk["uncond"] = text.run(None, {"tokens": tk["empty_tokens"]})[0][0]        # once, as a deployment would
        pk["cond"] = pk["cond"].astype(np.float32).copy()
    phases["load_end"] = er.stamp("load end")
    rss_load = peak_rss_mib()
    if args.idle:
        phases["idle_start"] = er.stamp(f"idle {args.idle} s (baseline for energy)")
        time.sleep(args.idle)
        phases["idle_end"] = er.stamp("idle end")

    def one(i: int) -> tuple[float, float]:
        t0 = time.perf_counter()
        if text is not None:
            pk["cond"][i] = text.run(None, {"tokens": tk["tokens"][i % len(tk["tokens"]):i % len(tk["tokens"]) + 1]})[0][0]
        t1 = time.perf_counter()
        er.motion(pk, i, main, per_step, scales)
        t2 = time.perf_counter()
        return (t2 - t0) * 1000, (t1 - t0) * 1000

    n = len(pk["names"])
    for i in range(args.warmup):
        one(i % n)
    rounds = []
    for r in range(args.rounds):
        if r and args.cooldown:
            time.sleep(args.cooldown)
        before = er.board_state()
        start = er.stamp(f"round {r + 1} start")
        tot, enc = [], []
        for m in range(args.motions):
            a, b = one(m % n)
            tot.append(a)
            enc.append(b)
        end = er.stamp(f"round {r + 1} end")
        med = statistics.median(tot)
        rounds.append({"start": start, "end": end, "ms_per_motion": tot, "encoder_ms": enc, "median_ms": med,
                       "median_encoder_ms": statistics.median(enc), "real_time_factor": motion_s / (med / 1000),
                       "before": before, "after": er.board_state()})
        print(f"  round {r + 1}: median {med:.0f} ms per motion (encoder {statistics.median(enc):.1f} ms), "
              f"real-time factor {motion_s / (med / 1000):.2f}, {before} -> {rounds[-1]['after']}", flush=True)
    import onnxruntime as ort
    res = {"onnx": args.onnx, "step_onnx": args.step_onnx, "text_onnx": args.text_onnx,
           "guidance_off_last": args.guidance_off_last, "threads": args.threads, "motions_per_round": args.motions,
           "motion_seconds": motion_s, "rounds": rounds, "phases": phases,
           "median_of_round_medians_ms": statistics.median(r["median_ms"] for r in rounds),
           "peak_rss_mib_after_load": rss_load, "peak_rss_mib": peak_rss_mib(),
           "machine": f"{os.uname().machine if hasattr(os, 'uname') else ''} {er._read('/proc/device-tree/model') or ''}",
           "onnxruntime": ort.__version__, "cpus": os.cpu_count()}
    print(json.dumps({k: res[k] for k in ("median_of_round_medians_ms", "peak_rss_mib", "threads", "text_onnx")}, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1))


def sustained(args) -> None:
    pk = er.load_pack(args.pack)
    steps = len(pk["sampler_timesteps"])
    scales = {s: 1.0 for s in range(steps - args.guidance_off_last, steps)}
    main, per_step = er.nets(args)
    n, minutes = len(pk["names"]), []
    start = er.stamp(f"sustained {args.duration:.0f} s start")
    t_end, i, cur, t_min = start + args.duration, 0, [], start + 60
    while time.time() < t_end:
        t0 = time.perf_counter()
        er.motion(pk, i % n, main, per_step, scales)
        cur.append((time.perf_counter() - t0) * 1000)
        i += 1
        if time.time() >= t_min:
            st = er.board_state()
            minutes.append({"minute": len(minutes) + 1, "motions": len(cur), "median_ms": statistics.median(cur),
                            "max_ms": max(cur), "temp_c": st["temp_c"], "cpu0_mhz": st["cpu0_mhz"], "flags": throttled()})
            print(f"  minute {len(minutes)}: {len(cur)} motions, median {statistics.median(cur):.0f} ms, "
                  f"{st['temp_c']} C, {st['cpu0_mhz']} MHz, {minutes[-1]['flags']}", flush=True)
            cur, t_min = [], t_min + 60
    end = er.stamp("sustained end")
    res = {"onnx": args.onnx, "threads": args.threads, "duration_s": end - start, "motions": i, "minutes": minutes,
           "start": start, "end": end, "peak_rss_mib": peak_rss_mib()}
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check-text")
    c.add_argument("--text-onnx", required=True)
    c.add_argument("--tokens", required=True)
    c.add_argument("--threads", type=int, default=4)
    c.add_argument("--max-rel", type=float, default=1e-4, help="stop if the relative error exceeds this")
    c.add_argument("--out", default="")
    for name in ("bench", "sustained"):
        p = sub.add_parser(name)
        p.add_argument("--onnx", required=True)
        p.add_argument("--step-onnx", action="append", default=[])
        p.add_argument("--pack", required=True)
        p.add_argument("--guidance-off-last", type=int, default=0)
        p.add_argument("--threads", type=int, default=4)
        p.add_argument("--out", default="")
        if name == "bench":
            p.add_argument("--text-onnx", default="")
            p.add_argument("--tokens", default="")
            p.add_argument("--rounds", type=int, default=1)
            p.add_argument("--motions", type=int, default=20)
            p.add_argument("--warmup", type=int, default=2)
            p.add_argument("--cooldown", type=float, default=0)
            p.add_argument("--idle", type=float, default=60)
        else:
            p.add_argument("--duration", type=float, default=1500)
    a = ap.parse_args()
    {"check-text": check_text, "bench": bench, "sustained": sustained}[a.cmd](a)


if __name__ == "__main__":
    main()
