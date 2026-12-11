"""GPU energy per motion on the cluster GPU (the authors' research log 2026-11-06d): Light-T2M FP32 sampling of the whole test split,
with board power logged by `nvidia-smi --query-gpu=power.draw -lms 100`. For the edge-versus-cloud sentence of the paper.

Phases, each stamped: idle with the model loaded (baseline), one warm-up batch, a pass of the CLIP text encoder alone
over every batch (so it can be subtracted: the Orin figure excludes the text encoder), then `model.sample_motion` over
every test batch. Data loading is done before the measurement. Energy is the integral of power.draw over a phase
(trapezoid on the samples' arrival times). Reports J per motion gross, above idle, and without the text encoder, with
the batch size. GPU board power only: host CPU, memory, cooling and network are not included.

    python tools/h100_energy.py --lt2m $LT2M --ckpt $LT2M/checkpoints/hml3d.ckpt --batch-size 32 --out $OUT/h100_energy.json

Batch-1 latency for the edge-versus-cloud comparison (UPDATES 2026-11-25):

    python tools/h100_energy.py ... --batch-size 1 --fixed-frames 196 --max-clips 100 --per-motion [--half]

--fixed-frames N generates N frames for every caption, as the Jetson's fixed-shape engines do (196 = 9.8 s); the
motion tensor passed to the sampler is then zeros of that shape (sample_motion uses it only for its shape), so no
dataset motion is read. --per-motion synchronises after every batch and reports the median and the 10th / 90th
percentiles of the time per motion, text encoder included. --half runs sampling under torch.autocast(float16).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tools"))


class PowerLog:
    """nvidia-smi power.draw (W) every `ms`, each sample stamped with time.time() on arrival."""

    def __init__(self, ms: int = 100, gpu: int = 0):
        self.samples, self.ms = [], ms
        self.p = subprocess.Popen(["nvidia-smi", "-i", str(gpu), "--query-gpu=power.draw", "--format=csv,noheader,nounits",
                                   "-lms", str(ms)], stdout=subprocess.PIPE, text=True, bufsize=1)
        self.t = threading.Thread(target=self._read, daemon=True)
        self.t.start()

    def _read(self):
        for line in self.p.stdout:
            try:
                self.samples.append((time.time(), float(line.strip())))
            except ValueError:
                pass

    def stop(self):
        self.p.terminate()
        self.p.wait(timeout=10)

    def energy(self, t0: float, t1: float) -> dict:
        s = [(t, w) for t, w in self.samples if t0 <= t <= t1]
        e = sum((b[0] - a[0]) * (a[1] + b[1]) / 2 for a, b in zip(s, s[1:]))
        span = s[-1][0] - s[0][0] if len(s) > 1 else 0.0
        mean = e / span if span else float("nan")
        return {"seconds": t1 - t0, "samples": len(s), "mean_w": mean, "energy_j": mean * (t1 - t0)}


def main() -> None:
    import torch
    from eval_biomech import build, load_weights

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lt2m", required=True, type=Path)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--idle", type=float, default=30.0)
    ap.add_argument("--interval-ms", type=int, default=100)
    ap.add_argument("--max-clips", type=int, default=0, help="0 = whole test split")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--fixed-frames", type=int, default=0, help="generate this many frames per caption (zeros as shape)")
    ap.add_argument("--per-motion", action="store_true", help="synchronise per batch; report median and percentiles")
    ap.add_argument("--half", action="store_true", help="sample under torch.autocast(float16)")
    ap.add_argument("--warmup", type=int, default=1, help="warm-up batches before timing")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    out = args.out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    log = lambda s: print(f"[{time.strftime('%H:%M:%S')}] {s}", flush=True)

    dm, model = build(args.lt2m.resolve(), out.parent, args.batch_size)
    load_weights(model, str(Path(args.ckpt).resolve()))
    model.to("cuda").eval()
    from src.data.utils import gcn_collate
    loader = torch.utils.data.DataLoader(dm.test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0,
                                         collate_fn=gcn_collate)
    batches, n = [], 0
    for b in loader:                                          # loaded before the measurement
        txt = list(b["text"])
        if args.fixed_frames:                                 # shape only: no dataset motion is kept
            k = len(txt)
            m = torch.zeros(k, args.fixed_frames, b["motion"].shape[-1])
            l = torch.full((k,), args.fixed_frames, dtype=b["motion_len"].dtype)
        else:
            m, l = b["motion"], b["motion_len"]
        batches.append((m, l, txt))
        n += len(txt)
        if args.max_clips and n >= args.max_clips:
            break
    log(f"{n} test captions in {len(batches)} batches of up to {args.batch_size}"
        + (f", {args.fixed_frames} frames each" if args.fixed_frames else ""))
    dev = "cuda"
    amp = (lambda: torch.autocast("cuda", dtype=torch.float16)) if args.half else (lambda: torch.autocast("cuda", enabled=False))

    def sample(m, l, txt):
        with amp():
            model.sample_motion(m[:, :int(l.max())].to(dev), l.to(dev), txt)

    pw = PowerLog(args.interval_ms)
    sync = torch.cuda.synchronize
    try:
        time.sleep(2)
        t0 = time.time(); time.sleep(args.idle); t1 = time.time()
        idle = pw.energy(t0, t1)
        log(f"idle {idle['mean_w']:.1f} W over {idle['samples']} samples")
        torch.manual_seed(args.seed)
        motion_ms = []
        with torch.no_grad():
            for i in range(args.warmup):
                sample(*batches[i % len(batches)]); sync()
            t2 = time.time()
            for m, l, txt in batches:
                model.text_encoder(txt + [""] * len(txt), dev)
            sync(); t3 = time.time()
            for i, (m, l, txt) in enumerate(batches):
                if args.per_motion:
                    a = time.perf_counter()
                    sample(m, l, txt); sync()
                    motion_ms.append(1000 * (time.perf_counter() - a) / len(txt))
                else:
                    sample(m, l, txt)
                if (i + 1) % 20 == 0:
                    sync()
                    log(f"  {i + 1}/{len(batches)} batches, {time.time() - t3:.1f} s")
            sync(); t4 = time.time()
        time.sleep(1.0)
    finally:
        pw.stop()
    text, gen = pw.energy(t2, t3), pw.energy(t3, t4)
    per = lambda e: e / n
    res = {"gpu": torch.cuda.get_device_name(0), "ckpt": str(args.ckpt), "batch_size": args.batch_size, "motions": n,
           "interval_ms": args.interval_ms, "idle": idle, "text_encoder_pass": text, "sampling": gen,
           "ms_per_motion": 1000 * gen["seconds"] / n,
           "j_per_motion": per(gen["energy_j"]),
           "j_per_motion_above_idle": per(gen["energy_j"] - idle["mean_w"] * gen["seconds"]),
           "j_per_motion_without_text_encoder": per(gen["energy_j"] - text["energy_j"]),
           "fixed_frames": args.fixed_frames, "half": args.half, "warmup_batches": args.warmup,
           "text_encoder_ms_per_motion": 1000 * text["seconds"] / n,
           "note": "GPU board power only (nvidia-smi power.draw); " + ("FP16 autocast" if args.half else "FP32")
                   + f"; batch {args.batch_size}; 10 UniPC steps, guidance 4; time includes the text encoder"}
    if motion_ms:
        import statistics
        q = sorted(motion_ms)
        res["per_motion_ms"] = {"median": statistics.median(q), "p10": q[int(0.1 * (len(q) - 1))],
                                "p90": q[int(0.9 * (len(q) - 1))], "min": q[0], "max": q[-1], "n": len(q)}
    out.write_text(json.dumps(res, indent=1))
    log(f"sampling {gen['seconds']:.1f} s at {gen['mean_w']:.0f} W: {res['ms_per_motion']:.2f} ms and "
        f"{res['j_per_motion']:.3f} J per motion (above idle {res['j_per_motion_above_idle']:.3f}, without the text "
        f"encoder {res['j_per_motion_without_text_encoder']:.3f}), batch {args.batch_size}; wrote {out}")


if __name__ == "__main__":
    main()
