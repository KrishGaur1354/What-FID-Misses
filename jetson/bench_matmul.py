"""Matrix-multiply throughput on the Jetson GPU in FP32 and FP16, and INT8 on the CPU (Phase J3).

    python bench_matmul.py --size 1024 --seconds 10

PyTorch has no 8-bit integer GEMM on CUDA, so the INT8 row is a quantized linear layer on
the CPU (qnnpack) and is not comparable with the GPU rows; 8-bit on the GPU is measured
with a TensorRT engine instead (`trtexec --int8`). A pre-estimate, not a model result.
"""
from __future__ import annotations

import argparse
import time

import torch


def gpu(dtype, n, seconds):
    a = torch.randn(n, n, device="cuda", dtype=dtype)
    b = torch.randn(n, n, device="cuda", dtype=dtype)
    for _ in range(10):
        a @ b
    torch.cuda.synchronize()
    k, t0 = 0, time.time()
    while time.time() - t0 < seconds:
        for _ in range(20):
            a @ b
        torch.cuda.synchronize()
        k += 20
    return k / (time.time() - t0)


def cpu_int8(n, seconds):
    torch.backends.quantized.engine = "qnnpack"
    lin = torch.ao.nn.quantized.Linear(n, n)
    x = torch.quantize_per_tensor(torch.randn(n, n), 0.05, 128, torch.quint8)
    for _ in range(3):
        lin(x)
    k, t0 = 0, time.time()
    while time.time() - t0 < seconds:
        lin(x)
        k += 1
    return k / (time.time() - t0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--seconds", type=float, default=10.0)
    args = ap.parse_args()
    n = args.size
    gflop = 2 * n ** 3 / 1e9
    print(f"torch {torch.__version__}, cuda {torch.cuda.is_available()}, {n} x {n} matmul")
    with torch.no_grad():
        for name, dt in (("FP32 GPU", torch.float32), ("FP16 GPU", torch.float16)):
            r = gpu(dt, n, args.seconds)
            print(f"{name}: {r:8.1f} matmul/s  {r * gflop:7.1f} GFLOP/s", flush=True)
        try:
            r = cpu_int8(n, min(args.seconds, 5.0))
            print(f"INT8 CPU (qnnpack linear, not comparable with the GPU rows): {r:8.1f} /s")
        except Exception as exc:
            print(f"INT8 CPU: not available ({exc})")
