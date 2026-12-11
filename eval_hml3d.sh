#!/usr/bin/env bash
# Standard metrics and physics panel of FP32 and the quantized checkpoints of quantize_hml3d.sh,
# in one run, on the full test split: 20 replications of FID / R-precision / MM-Dist / diversity,
# physics on the first 3, every configuration paired clip by clip with FP32 (same captions and noise).
# Needs a CUDA GPU. Usage: HML=/path/to/HumanML3D sh eval_hml3d.sh   (DATASET=kit for KIT-ML)
set -euo pipefail
cd "$(dirname "$0")"

DATASET=${DATASET:-hml3d}
LT2M=${LT2M:-vendor/light-t2m}
HML=${HML:?set HML to the processed HumanML3D (or KIT-ML) folder}
SEED=${SEED:-0}
N_CALIB=${N_CALIB:-512}
REPS=${REPS:-20}
BIO_REPS=${BIO_REPS:-3}
WORKERS=${WORKERS:-$(( $(nproc) > 1 ? $(nproc) - 1 : 1 ))}
OUT=${OUT:-results/eval_$DATASET}
QDIR=$LT2M/checkpoints/quant
FP=$LT2M/checkpoints/$DATASET.ckpt
export PROJECT_ROOT=$LT2M

CKPTS=(--ckpt "FP32=$FP")
for b in 6 5 4; do
    CKPTS+=(--ckpt "GPTQ_W$b=$QDIR/${DATASET}_gptq_train${N_CALIB}s${SEED}_w$b.ckpt")
done
for a in uniform5 firstlast dapq fid phys mixdq w4_head8; do
    ck=$QDIR/${DATASET}_mix_${a}_s$SEED.ckpt
    [ -f "$ck" ] && CKPTS+=(--ckpt "$a=$ck")
done

python tools/eval_biomech.py --dataset "$DATASET" --lt2m "$LT2M" --hml "$HML" "${CKPTS[@]}" \
    --reps "$REPS" --bio-reps "$BIO_REPS" --workers "$WORKERS" --no-roundtrip --no-fk --out "$OUT"
echo "done: $OUT/summary.json"
