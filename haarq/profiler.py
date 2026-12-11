"""Efficiency profiling: rate (bits), latency, memory, and an energy estimate.

Design choice for an *edge / low-power* paper: the primary efficiency axis is the
representation rate (bits per frame, compression ratio). It is hardware-
independent and perfectly reproducible, and on quantized workloads energy and
memory traffic scale with bits moved. Latency and an energy *estimate* are
reported as secondary, machine-dependent numbers.

For real Joules on the target board, fill in `measure_energy_*` hooks:
  * Linux/Intel CPU  -> RAPL (`/sys/class/powercap/intel-rapl/.../energy_uj`)
  * NVIDIA GPU       -> pynvml `nvmlDeviceGetTotalEnergyConsumption`
  * NVIDIA Jetson    -> `tegrastats` / jetson-stats INA rails
"""
import time
import tracemalloc

import numpy as np

# Rough CPU package power for the laptop-class energy *estimate* (override per machine).
DEFAULT_CPU_TDP_W = 28.0

FP32_BITS_PER_FRAME = 22 * 3 * 32  # 2112: the uncompressed reference


def profile_method(method, x, repeats=30):
    """Run a quantizer many times and collect quality-independent cost metrics."""
    # one warm-up (codebook training, JIT of numpy paths, etc.)
    res = method.encode_decode(x)
    bits_per_frame = res["bits_per_frame"]

    tracemalloc.start()
    t0 = time.perf_counter()
    c0 = time.process_time()
    for _ in range(repeats):
        method.encode_decode(x)
    wall = (time.perf_counter() - t0) / repeats
    cpu = (time.process_time() - c0) / repeats
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    T = x.shape[0]
    total_bits = bits_per_frame * T
    energy_est_mj = cpu * DEFAULT_CPU_TDP_W * 1000.0  # mJ; CPU-time * TDP

    return {
        "bits_per_frame": bits_per_frame,
        "compression_x": FP32_BITS_PER_FRAME / bits_per_frame,
        "kbits_per_clip": total_bits / 1000.0,
        "latency_ms": wall * 1000.0,
        "cpu_ms": cpu * 1000.0,
        "peak_mem_kb": peak / 1024.0,
        "energy_est_mj": energy_est_mj,
        "result": res,
    }


# ----- real-hardware energy hooks (no-ops unless the platform supports them) -----

def measure_energy_rapl_uj():
    """Return cumulative CPU package energy in microjoules, or None if unavailable."""
    import glob
    for p in glob.glob("/sys/class/powercap/intel-rapl:*/energy_uj"):
        try:
            with open(p) as f:
                return int(f.read().strip())
        except OSError:
            continue
    return None


def measure_energy_nvml_uj():
    """Return cumulative GPU energy in microjoules via NVML, or None."""
    try:
        import pynvml
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        mj = pynvml.nvmlDeviceGetTotalEnergyConsumption(h)  # millijoules
        return mj * 1000
    except Exception:
        return None
