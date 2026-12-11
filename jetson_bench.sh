#!/usr/bin/env bash
# Jetson Orin Nano: build the TensorRT engines of the denoiser, check them against PyTorch,
# then time 100 motions per engine with the board's power rails logged (Section V-G of the paper).
# Copy to the board: denoiser_fixed.onnx and trt_pack.npz (README, Jetson), jetson/ and tools/trt_check.py.
# The paper's timings: MAXN_SUPER, `sudo jetson_clocks`, desktop off (text mode), precomputed sampler.
# Usage: sh jetson_bench.sh [workdir]
set -euo pipefail
cd "$(dirname "$0")"

W=${1:-results/onnx}
TRTEXEC=${TRTEXEC:-/usr/src/tensorrt/bin/trtexec}
OUT=${OUT:-results/jetson}
MOTIONS=${MOTIONS:-100}
mkdir -p "$OUT"

# 1. engines: strict FP32 (no TF32) and FP16
"$TRTEXEC" --onnx="$W/denoiser_fixed.onnx" --saveEngine="$W/denoiser_fp32_strict.engine" --noTF32
"$TRTEXEC" --onnx="$W/denoiser_fixed.onnx" --saveEngine="$W/denoiser_fp16.engine" --fp16

# 2. does each engine reproduce PyTorch over a full 10-step sample?
for e in fp32_strict fp16; do
    python tools/trt_check.py check --engine "$W/denoiser_$e.engine" --pack "$W/trt_pack.npz"
done

# 3. idle baseline, then time and energy per motion (ungated and gated: guidance off on step 10)
python jetson/measure.py --label idle --out "$OUT" --idle 60
for e in fp32_strict fp16; do
    for g in 0 1; do
        python jetson/measure.py --label "${e}_gate$g" --out "$OUT" --idle-from "$OUT/idle.json" -- \
            python jetson/bench_t2m.py --engine "$W/denoiser_$e.engine" --pack "$W/trt_pack.npz" \
                --motions "$MOTIONS" --warmup 5 --sampler fixed --guidance-off-last "$g" \
                --out "$OUT/${e}_gate$g.json"
    done
done
echo "done: $OUT"
