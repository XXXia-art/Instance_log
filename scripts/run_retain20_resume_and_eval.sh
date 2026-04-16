#!/bin/bash

set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-/home/lzh/anaconda3/envs/SPEED/bin/python}"
GPU="${GPU:?GPU is required}"
LOG_DIR="${LOG_DIR:-logs/night_runs/resume_sampling_20260414}"
BATCH_SIZE="${BATCH_SIZE:-1}"

RETAIN20_CONTENTS="Peter Griffin;Stewie Griffin;He-Man;Herbert;The Hex Girls;Captain Hook;Iroh;Jinx;Joker;Korra;Edna Krabappel;Krusty the Clown;Troy McClure;Edna Mode;Alucard;Renee Montoya;Harley Quinn;She-Ra;Metro-Goldwyn-Mayer;United Artists"

mkdir -p "$LOG_DIR"

run_method() {
  local method="$1"
  local save_root

  case "$method" in
    alpha_delta)
      save_root="logs/Alpha_delta_skipretain_g4_keep10"
      ;;
    speed)
      save_root="logs/Speed_skipretain_g4_keep10"
      ;;
    *)
      echo "[ERROR] unknown method: $method"
      exit 1
      ;;
  esac

  echo
  echo "=================================================="
  echo "[${method}] resume retain20 sampling"
  echo "=================================================="
  METHOD="$method" GPU="$GPU" BATCH_SIZE="$BATCH_SIZE" PYTHON_BIN="$PYTHON_BIN" \
    bash scripts/sample_step100_retain20_resume.sh

  echo
  echo "=================================================="
  echo "[${method}] eval retain20"
  echo "=================================================="
  CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON_BIN" src/clip_score_cal.py \
    --contents "$RETAIN20_CONTENTS" \
    --root_path "${save_root}/instance/step_100" \
    --pretrained_path "data/pretrain/instance"

  echo
  echo "=================================================="
  echo "[${method}] summarize retain20"
  echo "=================================================="
  "$PYTHON_BIN" scripts/summarize_record_metrics.py \
    --root-path "${save_root}/instance/step_100" \
    --contents "$RETAIN20_CONTENTS" \
    --output-csv "${save_root}/instance/step_100/summary_retain20_metrics.csv"
}

run_method alpha_delta
run_method speed

echo
echo "✅ retain20 resume + eval finished on GPU ${GPU}"
