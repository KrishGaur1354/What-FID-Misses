"""Time the Light-T2M sampler with a TensorRT engine, the whole loop on the GPU (Phase J4).

    python bench_t2m.py --engine ~/onnx_test/denoiser_fp16.engine --pack ~/onnx_test/trt_pack.npz \
        --motions 50 --warmup 5

One motion = 10 UniPC steps, each one engine call on a batch of 2 (conditional and
unconditional), 196 frames. The text encoder is not included: the text embedding comes
from the pack. Options mirror the quality tests: another engine for the last steps,
guidance off on the last steps. Wrap it in `measure.py` for power and energy.

Needs `trt_check.py` in the same folder (or the repo layout).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import trt_check                                                       # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--engine", required=True)
    ap.add_argument("--pack", required=True, help="trt_pack.npz (one prompt: text embedding, noise, scheduler)")
    ap.add_argument("--last-engine", default="")
    ap.add_argument("--last-steps", type=int, default=1)
    ap.add_argument("--guidance-off-last", type=int, default=0)
    ap.add_argument("--motions", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--io", default="fast", choices=["fast", "legacy"],
                    help="fast: inputs bound once, engine on its own CUDA stream; legacy: as in the quality runs")
    ap.add_argument("--scheduler-device", default="cuda", choices=["cuda", "cpu"],
                    help="where the UniPC arithmetic runs; the denoiser is always on the GPU")
    ap.add_argument("--sampler", default="diffusers", choices=["diffusers", "fixed"],
                    help="diffusers: the UniPC scheduler object (the reference); fixed: its arithmetic "
                         "precomputed as per-step coefficients (trt_check.FixedUniPC), all on the GPU")
    ap.add_argument("--out", default="", help="write the numbers to this JSON file")
    args = ap.parse_args()

    import diffusers
    import torch
    pk = dict(np.load(os.path.expanduser(args.pack), allow_pickle=False))   # read once
    dev = torch.device("cuda")
    steps, g0 = int(pk["step_num"]), float(pk["guidance_scale"])
    main_net = trt_check.load_engine(args.engine, keep_on_gpu=True, fast_io=args.io == "fast")
    last_net = trt_check.load_engine(args.last_engine, keep_on_gpu=True, fast_io=args.io == "fast") if args.last_engine else None
    nets = [last_net if last_net is not None and i >= steps - args.last_steps else main_net for i in range(steps)]
    scales = [1.0 if i >= steps - args.guidance_off_last else g0 for i in range(steps)]
    cfg = json.loads(str(pk["scheduler_config"]))
    try:                                                  # UniPC solves a 1x1 or 2x2 system per step
        torch.linalg.solve(torch.eye(2, device=dev), torch.ones(2, device=dev))
    except RuntimeError as exc:                           # torch's CUDA linalg library does not load on this board
        gpu_solve = torch.linalg.solve
        torch.linalg.solve = lambda A, B, **kw: gpu_solve(A.cpu(), B.cpu(), **kw).to(A.device)
        print(f"note: torch.linalg.solve runs on the CPU ({str(exc).splitlines()[0][:80]}); "
              "it handles a 2x2 system per sampler step, counted in the loop time")
    sdev = torch.device(args.scheduler_device)
    te = torch.from_numpy(pk["text_emb"]).to(dev)
    init = torch.from_numpy(pk["init"]).to(sdev)

    def one_motion():
        sched = getattr(diffusers, str(pk["scheduler_class"])).from_config(cfg)
        sched.set_timesteps(steps, device=sdev)
        alphas = sched.alphas_cumprod.to(sdev)
        x = init.clone() * sched.init_noise_sigma
        t_net = 0.0
        for i, t in enumerate(sched.timesteps):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = nets[i](x.repeat(2, 1, 1), t.repeat(2), te)
            torch.cuda.synchronize()
            t_net += time.perf_counter() - t0                 # includes input copies when the scheduler is on the CPU
            out = out.to(sdev)
            cond, uncond = out.chunk(2)
            a = alphas[t]
            cond_eps = (x - a ** 0.5 * cond) / (1 - a) ** 0.5
            uncond_eps = (x - a ** 0.5 * uncond) / (1 - a) ** 0.5
            x = sched.step(uncond_eps + scales[i] * (cond_eps - uncond_eps), t, x).prev_sample.float()
        torch.cuda.synchronize()
        return x, t_net

    if args.sampler == "fixed":
        fx = trt_check.FixedUniPC(pk)
        A, G = [float(v) for v in fx.A], fx.G.tolist()
        ts = fx.timesteps.to(dev)
        x0 = torch.from_numpy(pk["init"]).to(dev) * fx.init_sigma
        reference = one_motion

        def one_motion():
            x, ds, t_net = x0, [], 0.0
            for i in range(steps):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                out = nets[i](x.repeat(2, 1, 1), ts[i].repeat(2), te)
                torch.cuda.synchronize()
                t_net += time.perf_counter() - t0
                cond, uncond = out.chunk(2)
                ds.append(uncond + scales[i] * (cond - uncond))
                x = A[i + 1] * x0
                for j in range(i + 1):
                    x = x + G[i + 1][j] * ds[j]
            torch.cuda.synchronize()
            return x, t_net
        a, b = one_motion()[0].float().cpu().numpy(), reference()[0].float().cpu().numpy()
        sampler_diff = float(np.abs(a - b).max())
        print(f"fixed sampler against the diffusers sampler on this engine: max |difference| {sampler_diff:.2e} "
              f"(max |x| {float(np.abs(b).max()):.2f})")
    for _ in range(args.warmup):
        one_motion()
    total, net = [], []
    if args.motions == 0:                                 # loading and warm-up only: the baseline to subtract for energy
        print(f"0 motions: engines loaded, {args.warmup} warm-up motions run")
        return
    for _ in range(args.motions):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        x, t_net = one_motion()
        total.append(time.perf_counter() - t0)
        net.append(t_net)
    q = sorted(total)
    res = {"engine": args.engine, "last_engine": args.last_engine,
           "last_steps": args.last_steps if args.last_engine else 0,
           "guidance_off_last": args.guidance_off_last, "motions": args.motions, "warmup": args.warmup,
           "scheduler_device": args.scheduler_device, "io": args.io, "sampler": args.sampler,
           "sampler_max_abs_diff_vs_diffusers": sampler_diff if args.sampler == "fixed" else None,
           "ms_per_motion_mean": 1000 * statistics.mean(total), "ms_per_motion_median": 1000 * statistics.median(total),
           "ms_per_motion_p95": 1000 * q[int(0.95 * (len(q) - 1))], "ms_per_motion_sd": 1000 * statistics.pstdev(total),
           "ms_denoiser_per_motion_mean": 1000 * statistics.mean(net),
           "denoiser_share": statistics.mean(net) / statistics.mean(total),
           "output_finite": bool(torch.isfinite(x).all()), "frames": int(x.shape[1])}
    print(f"{args.motions} motions: {res['ms_per_motion_mean']:.1f} ms per motion (median {res['ms_per_motion_median']:.1f}, "
          f"p95 {res['ms_per_motion_p95']:.1f}, sd {res['ms_per_motion_sd']:.1f}); denoiser "
          f"{res['ms_denoiser_per_motion_mean']:.1f} ms = {100 * res['denoiser_share']:.0f}% of the loop; "
          f"output finite: {res['output_finite']}")
    if args.out:
        Path(os.path.expanduser(args.out)).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
