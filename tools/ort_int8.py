"""8-bit Light-T2M denoiser with ONNX Runtime on a CPU (the Raspberry Pi 5 path; IoT-J plan).

The exported denoiser (``export_onnx.py``: 196 frames, batch 2, selective scan unrolled into
plain operators) is quantized statically to the QDQ format. 8 bits go exactly where the
paper's simulation puts them: the 60 weight layers (MatMul, Gemm, Conv) with per-channel
symmetric INT8 weights, and their inputs as per-tensor asymmetric UINT8 activations with
0.01 / 99.99 percentile ranges. The scan (Einsum), normalisation and the rest stay in float.
Ranges are calibrated on denoiser inputs from the model's own sampler on TRAIN captions
(``calib_pack.npz`` of ``jetson_gen.py make-calib``), by default sampler steps 1-8, the
8-bit steps of the recipe; steps 9-10 then run the FP32 graph (``jetson_gen.py run
--last-engine``).

    # laptop or board: quantize, then check against FP32 and time one call
    python tools/ort_int8.py quantize --onnx denoiser_fixed.onnx \
        --calib calib_pack.npz --steps 0-7 --n 96 --out denoiser_int8_s1to8.onnx
    python tools/ort_int8.py check --fp32 denoiser_fixed.onnx --int8 denoiser_int8_s1to8.onnx \
        --calib calib_pack.npz --threads 4

Whole motions (quality) run through ``jetson_gen.py run``, which loads .onnx files with this
backend; timing on the board runs through ``ort_int8.py bench``.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

INPUTS = ("x", "t", "text_emb")


def parse_steps(spec: str) -> list:
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def calib_feeds(pack_path: Path, steps: list, n: int, seed: int = 0) -> list:
    """Up to ``n`` denoiser calls of the calibration pack on the given sampler steps."""
    z = np.load(pack_path, allow_pickle=False)
    pk = {k: z[k] for k in ("x", "t", "text_emb")}                     # read once
    order = [int(s) for s in z["steps"]]                              # pack row i is step order[i % len]
    rows = [i for i in range(len(pk["x"])) if order[i % len(order)] in steps]
    rng = np.random.default_rng(seed)
    rows = sorted(rng.choice(rows, size=min(n, len(rows)), replace=False).tolist())
    return [{"x": pk["x"][i].astype(np.float32), "t": pk["t"][i].astype(np.int64),
             "text_emb": pk["text_emb"][i].astype(np.float32)} for i in rows]


def session(path, threads: int = 0):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if threads:
        so.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def quantize(args) -> None:
    """One graph calibrated on all of ``--steps``, or with ``--per-step`` one graph per step
    (``<out stem>_s<step>.onnx``), the per-step ranges of the paper's simulation."""
    if args.per_step:
        out = Path(args.out)
        for s in parse_steps(args.steps):
            one = argparse.Namespace(**{**vars(args), "steps": str(s), "per_step": False,
                                        "out": out.with_name(f"{out.stem}_s{s}{out.suffix}")})
            quantize(one)
        return
    from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat,
                                          QuantType, quantize_static)
    feeds = calib_feeds(args.calib, parse_steps(args.steps), args.n, args.seed)

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter(feeds)

        def get_next(self):
            return next(self.it, None)

    import onnx
    import re
    rx = re.compile(args.exclude) if args.exclude else None
    excluded = [n.name for n in onnx.load(str(args.onnx)).graph.node
                if rx and n.op_type in ("MatMul", "Gemm", "Conv") and rx.search(n.name)]
    t0 = time.time()
    fmt = QuantFormat.QOperator if args.format == "qoperator" else QuantFormat.QDQ
    quantize_static(str(args.onnx), str(args.out), Reader(), quant_format=fmt,
                    op_types_to_quantize=["MatMul", "Gemm", "Conv"], per_channel=True,
                    nodes_to_exclude=excluded,
                    weight_type=QuantType.QInt8,
                    activation_type=QuantType.QInt8 if args.trt else QuantType.QUInt8,
                    calibrate_method=CalibrationMethod.Percentile,
                    extra_options={"CalibPercentile": args.percentile, "WeightSymmetric": True,
                                   "ActivationSymmetric": bool(args.trt),
                                   "QuantizeBias": not args.trt})   # TensorRT: float biases (no INT32 DequantizeLinear)
    import onnx
    m = onnx.load(str(args.out))
    ops = {}
    for node in m.graph.node:
        ops[node.op_type] = ops.get(node.op_type, 0) + 1
    meta = {"op_counts": ops, "source": str(args.onnx), "calib": str(args.calib), "steps": args.steps, "calls": len(feeds),
            "percentile": args.percentile, "format": ("QOperator" if args.format == "qoperator" else "QDQ") + "; weights INT8 per channel, symmetric; " +
            ("activations INT8 per tensor, symmetric (TensorRT explicit quantization)" if args.trt
            else "activations UINT8 per tensor, asymmetric") + "; MatMul/Gemm/Conv only",
            "excluded_nodes": excluded,
            "quantize_linear_nodes": ops.get("QuantizeLinear", 0), "dequantize_linear_nodes": ops.get("DequantizeLinear", 0),
            "seconds": round(time.time() - t0, 1)}
    Path(str(args.out) + ".json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


def dynamic(args) -> None:
    """Dynamic INT8 (UPDATES 2026-11-25b): per-channel symmetric INT8 weights, activation ranges computed per call
    (MatMulInteger / ConvInteger), no calibration data."""
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic
    t0 = time.time()
    excluded = [x for x in args.exclude.split(",") if x]
    quantize_dynamic(str(args.onnx), str(args.out), op_types_to_quantize=args.ops.split(","),
                     per_channel=True, weight_type=QuantType.QInt8, nodes_to_exclude=excluded)
    ops = {}
    for node in onnx.load(str(args.out)).graph.node:
        ops[node.op_type] = ops.get(node.op_type, 0) + 1
    meta = {"source": str(args.onnx), "format": "dynamic; weights INT8 per channel, symmetric; activations UINT8 "
            "per call; " + args.ops, "excluded_nodes": excluded, "op_counts": ops, "seconds": round(time.time() - t0, 1)}
    Path(str(args.out) + ".json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


def time_calls(sess, feed, calls: int, warmup: int = 3) -> list:
    for _ in range(warmup):
        sess.run(None, feed)
    out = []
    for _ in range(calls):
        t0 = time.perf_counter()
        sess.run(None, feed)
        out.append((time.perf_counter() - t0) * 1000)
    return out


def check(args) -> None:
    """INT8 against FP32 on held-out calibration calls (relative output error), and the time of one call."""
    feeds = calib_feeds(args.calib, parse_steps(args.steps), args.n, seed=args.seed + 1)
    fp, q = session(args.fp32, args.threads), session(args.int8, args.threads)
    errs = []
    for f in feeds:
        a, b = fp.run(None, f)[0], q.run(None, f)[0]
        errs.append(float(np.linalg.norm(b - a) / np.linalg.norm(a)))
    tf, tq = time_calls(fp, feeds[0], args.calls), time_calls(q, feeds[0], args.calls)
    res = {"calls_compared": len(errs), "rel_error_mean": float(np.mean(errs)), "rel_error_max": float(np.max(errs)),
           "threads": args.threads, "ms_fp32_median": statistics.median(tf), "ms_int8_median": statistics.median(tq),
           "speedup": statistics.median(tf) / statistics.median(tq), "machine": _machine()}
    print(json.dumps(res, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1))


def bench(args) -> None:
    """Time whole motions: 10 sampler steps with the precomputed sampler, one graph per step range."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import torch
    import trt_check
    pk = np.load(args.pack, allow_pickle=False)
    one = {k: pk[k] for k in ("scheduler_config", "scheduler_class", "step_num", "guidance_scale")}
    steps = int(pk["step_num"])
    main = trt_check.load_onnx(args.onnx, args.threads)
    denoisers = {}
    if args.last_onnx:
        last = trt_check.load_onnx(args.last_onnx, args.threads)
        denoisers = {s: last for s in range(steps - args.last_steps, steps)}
    for spec in args.step_onnx:                       # STEP=file: per-step INT8 graphs
        s, _, path = spec.partition("=")
        denoisers[int(s)] = trt_check.load_onnx(path, args.threads)
    scales = {s: 1.0 for s in range(steps - args.guidance_off_last, steps)}
    loop = trt_check.FixedUniPC(one)
    times = []
    for i in range(args.warmup + args.motions):
        one["text_emb"] = np.stack([pk["cond"][i % len(pk["cond"])], pk["uncond"]]).astype(np.float32)
        one["init"] = pk["noise"][i % len(pk["noise"]):i % len(pk["noise"]) + 1].astype(np.float32)
        t0 = time.perf_counter()
        loop.run(main, one, torch, scales, denoisers)
        if i >= args.warmup:
            times.append((time.perf_counter() - t0) * 1000)
    res = {"onnx": str(args.onnx), "last_onnx": str(args.last_onnx), "last_steps": args.last_steps,
           "step_onnx": args.step_onnx,
           "guidance_off_last": args.guidance_off_last, "threads": args.threads, "motions": args.motions,
           "ms_per_motion_median": statistics.median(times), "ms_per_motion_mean": statistics.fmean(times),
           "machine": _machine()}
    print(json.dumps(res, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1))


def edge_pack(args) -> None:
    """Copy a generation pack and add the precomputed sampler, so the board needs no torch or
    diffusers (``edge_run.py``). Text embeddings and noise only: no caption text, no motion."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import trt_check
    z = np.load(args.pack, allow_pickle=False)
    pk = {k: z[k] for k in z.files}
    fx = trt_check.FixedUniPC(pk)
    n = args.n or len(pk["names"])
    for k in ("names", "cond", "noise"):
        pk[k] = pk[k][:n]
    pk.update(sampler_A=fx.A, sampler_G=fx.G, sampler_timesteps=fx.timesteps.numpy().astype(np.int64),
              sampler_init_sigma=np.float64(fx.init_sigma))
    np.savez_compressed(args.out, **pk)
    print(f"wrote {args.out}: {n} clips, {len(fx.timesteps)} sampler steps")


def _machine() -> str:
    import platform
    import onnxruntime as ort
    return f"{platform.machine()} {platform.processor() or platform.platform()}; onnxruntime {ort.__version__}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("quantize")
    q.add_argument("--onnx", required=True, type=Path)
    q.add_argument("--calib", required=True, type=Path)
    q.add_argument("--steps", default="0-7", help="sampler steps whose inputs calibrate the ranges (0 = first)")
    q.add_argument("--n", type=int, default=96, help="denoiser calls used for calibration")
    q.add_argument("--percentile", type=float, default=99.99)
    q.add_argument("--seed", type=int, default=0)
    q.add_argument("--per-step", action="store_true", help="one graph per sampler step in --steps")
    q.add_argument("--exclude", default="",
                   help="regex of MatMul/Gemm/Conv node names left in float; the simulation's points: "
                        "'mixer/conv1d/Conv|mixer/MatMul_1$' (Mamba conv1d and dt_proj inputs)")
    q.add_argument("--trt", action="store_true",
                   help="symmetric INT8 activations (zero point 0), as TensorRT's explicit Q/DQ mode requires")
    q.add_argument("--format", choices=("qdq", "qoperator"), default="qdq",
                   help="QDQ (the reported graphs) or QOperator (QLinearMatMul / QLinearConv)")
    q.add_argument("--out", required=True, type=Path)
    d = sub.add_parser("dynamic")
    d.add_argument("--onnx", required=True, type=Path)
    d.add_argument("--ops", default="MatMul,Gemm,Conv")
    d.add_argument("--exclude", default="", help="comma-separated node names left in float")
    d.add_argument("--out", required=True, type=Path)
    c = sub.add_parser("check")
    c.add_argument("--fp32", required=True, type=Path)
    c.add_argument("--int8", required=True, type=Path)
    c.add_argument("--calib", required=True, type=Path)
    c.add_argument("--steps", default="0-7")
    c.add_argument("--n", type=int, default=16)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--threads", type=int, default=4)
    c.add_argument("--calls", type=int, default=20)
    c.add_argument("--out", default="")
    b = sub.add_parser("bench")
    b.add_argument("--onnx", required=True)
    b.add_argument("--pack", required=True)
    b.add_argument("--last-onnx", default="")
    b.add_argument("--last-steps", type=int, default=2)
    b.add_argument("--guidance-off-last", type=int, default=0)
    b.add_argument("--step-onnx", action="append", default=[], help="STEP=graph.onnx for one sampler step, repeatable")
    b.add_argument("--threads", type=int, default=4)
    b.add_argument("--motions", type=int, default=10)
    b.add_argument("--warmup", type=int, default=2)
    b.add_argument("--out", default="")
    e = sub.add_parser("edge-pack")
    e.add_argument("--pack", required=True)
    e.add_argument("--n", type=int, default=0)
    e.add_argument("--out", required=True)
    args = ap.parse_args()
    {"quantize": quantize, "dynamic": dynamic, "check": check, "bench": bench, "edge-pack": edge_pack}[args.cmd](args)


if __name__ == "__main__":
    main()
