#!/usr/bin/env bash
# Weight quantization of Light-T2M (Section III of the paper), for one calibration seed.
#   1. GPTQ statistics from 512 train-split captions and lengths (the model's own sampler)
#   2. GPTQ checkpoints at 6, 5 and 4 bits
#   3. one-layer INT4 screen on the VALIDATION split and gradient scores
#   4. the mixed-precision allocations at the size of uniform 5 bits (5.57x)
# Needs a CUDA GPU. Usage: HML=/path/to/HumanML3D sh quantize_hml3d.sh   (DATASET=kit for KIT-ML)
set -euo pipefail
cd "$(dirname "$0")"

DATASET=${DATASET:-hml3d}
LT2M=${LT2M:-vendor/light-t2m}
HML=${HML:?set HML to the processed HumanML3D (or KIT-ML) folder}
SEED=${SEED:-0}
N_CALIB=${N_CALIB:-512}
OUT=${OUT:-results/quantize_$DATASET}
QDIR=$LT2M/checkpoints/quant
FP=$LT2M/checkpoints/$DATASET.ckpt
CALIB=$QDIR/calib_train_n${N_CALIB}_s$SEED.pt
export PROJECT_ROOT=$LT2M
mkdir -p "$OUT" "$QDIR"

python tools/calibrate.py --lt2m "$LT2M" --ckpt "$FP" --dataset "$DATASET" \
    --n-clips "$N_CALIB" --seed "$SEED" --out "$CALIB"

python tools/quantize_ckpt.py --ckpt "$FP" --repo "$LT2M" --bits 6 5 4 --out-dir "$QDIR" \
    --method gptq --calib "$CALIB" --tag "gptq_train${N_CALIB}s$SEED"

python tools/sensitivity.py --lt2m "$LT2M" --hml "$HML" --ckpt "$FP" --dataset "$DATASET" \
    --do grad --calib "$CALIB" --out "$OUT/grad"
python tools/sensitivity.py --lt2m "$LT2M" --hml "$HML" --ckpt "$FP" --dataset "$DATASET" \
    --do weights --split val --calib "$CALIB" --out "$OUT/val_screen"

python tools/mixed_ckpt.py --ckpt "$FP" --repo "$LT2M" --calib "$CALIB" \
    --screen "$OUT/val_screen/results.json" --screen-split val --grad "$OUT/grad/grad_scores.json" \
    --out-dir "$QDIR" --tag "_s$SEED"

echo "checkpoints in $QDIR: ${DATASET}_gptq_train${N_CALIB}s${SEED}_w{6,5,4}.ckpt, ${DATASET}_mix_<allocation>_s$SEED.ckpt"
