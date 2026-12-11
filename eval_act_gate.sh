#!/usr/bin/env bash
# 8-bit activations and the last-step guidance gate (Section V-D of the paper), simulated:
#   FP32, FP32 gated, W8A8 on all steps, W8A8 gated, and the recipe
#   (8-bit activations on steps 1-8, FP16 autocast on steps 9-10, guidance off on step 10).
# Activation ranges per sampler step from 512 train-split clips. Needs a CUDA GPU.
# Usage: HML=/path/to/HumanML3D sh eval_act_gate.sh   (DATASET=kit for KIT-ML)
set -euo pipefail
cd "$(dirname "$0")"

DATASET=${DATASET:-hml3d}
LT2M=${LT2M:-vendor/light-t2m}
HML=${HML:?set HML to the processed HumanML3D (or KIT-ML) folder}
SEED=${SEED:-0}
REPS=${REPS:-20}
BIO_REPS=${BIO_REPS:-3}
WORKERS=${WORKERS:-$(( $(nproc) > 1 ? $(nproc) - 1 : 1 ))}
OUT=${OUT:-results/act_gate_$DATASET}
QDIR=$LT2M/checkpoints/quant
FP=$LT2M/checkpoints/$DATASET.ckpt
I8=$QDIR/${DATASET}_int8.ckpt
ACT=$QDIR/act_train_n512_s$SEED.json
export PROJECT_ROOT=$LT2M
mkdir -p "$OUT" "$QDIR"

[ -f "$I8" ] || python tools/quantize_ckpt.py --ckpt "$FP" --repo "$LT2M" --bits 8 --out-dir "$QDIR"
python tools/calibrate_act.py --dataset "$DATASET" --lt2m "$LT2M" --ckpt "$FP" \
    --n-clips 512 --seed "$SEED" --out "$ACT"

python tools/eval_biomech.py --dataset "$DATASET" --lt2m "$LT2M" --hml "$HML" \
    --ckpt "FP32=$FP" \
    --ckpt "FP32_gate=$FP"      --guidance 'FP32_gate=9:1' \
    --ckpt "W8A8=$I8"           --act 'W8A8=pct_step:8' \
    --ckpt "W8A8_gate=$I8"      --act 'W8A8_gate=pct_step:8' --guidance 'W8A8_gate=9:1' \
    --ckpt "recipe=$I8"         --act 'recipe=pct_step:8:steps=0-7' --half 'recipe=8-9:autocast' \
                                --guidance 'recipe=9:1' \
    --act-calib "$ACT" \
    --reps "$REPS" --bio-reps "$BIO_REPS" --workers "$WORKERS" --no-roundtrip --no-fk --out "$OUT"
echo "done: $OUT/summary.json"
