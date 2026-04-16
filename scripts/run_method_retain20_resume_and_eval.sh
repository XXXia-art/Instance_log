#!/bin/bash

set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-/home/lzh/anaconda3/envs/SPEED/bin/python}"
GPU="${GPU:?GPU is required}"
METHOD="${METHOD:?METHOD is required: alpha_delta or speed}"
BATCH_SIZE="${BATCH_SIZE:-1}"

RETAIN20_CONTENTS="Peter Griffin;Stewie Griffin;He-Man;Herbert;The Hex Girls;Captain Hook;Iroh;Jinx;Joker;Korra;Edna Krabappel;Krusty the Clown;Troy McClure;Edna Mode;Alucard;Renee Montoya;Harley Quinn;She-Ra;Metro-Goldwyn-Mayer;United Artists"

case "$METHOD" in
  alpha_delta)
    SAVE_ROOT="logs/Alpha_delta_skipretain_g4_keep10"
    ;;
  speed)
    SAVE_ROOT="logs/Speed_skipretain_g4_keep10"
    ;;
  *)
    echo "[ERROR] unknown method: $METHOD"
    exit 1
    ;;
esac

echo
echo "=================================================="
echo "[${METHOD}] resume retain20 sampling"
echo "=================================================="
METHOD="$METHOD" GPU="$GPU" BATCH_SIZE="$BATCH_SIZE" PYTHON_BIN="$PYTHON_BIN" \
  bash scripts/sample_step100_retain20_resume.sh

echo
echo "=================================================="
echo "[${METHOD}] eval retain20"
echo "=================================================="
CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON_BIN" src/clip_score_cal.py \
  --contents "$RETAIN20_CONTENTS" \
  --root_path "${SAVE_ROOT}/instance/step_100" \
  --pretrained_path "data/pretrain/instance"

echo
echo "=================================================="
echo "[${METHOD}] summarize retain20"
echo "=================================================="
"$PYTHON_BIN" scripts/summarize_record_metrics.py \
  --root-path "${SAVE_ROOT}/instance/step_100" \
  --contents "$RETAIN20_CONTENTS" \
  --output-csv "${SAVE_ROOT}/instance/step_100/summary_retain20_metrics.csv"

echo
echo "✅ ${METHOD} retain20 resume + eval finished on GPU ${GPU}"
