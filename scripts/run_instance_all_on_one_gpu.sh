#!/bin/bash

set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-/home/lzh/anaconda3/envs/SPEED/bin/python}"
GPU="${GPU:-2}"
LOG_DIR="${LOG_DIR:-logs/night_runs}"
RUN_TAG="${RUN_TAG:-instance_all_gpu${GPU}_$(date +%Y%m%d_%H%M%S)}"
RUN_DIR="${LOG_DIR}/${RUN_TAG}"
mkdir -p "$RUN_DIR"

echo "[INFO] run_dir = ${RUN_DIR}"
echo "[INFO] gpu = ${GPU}"
echo "[INFO] policy = two full pipelines in parallel on the same GPU"

(
  env PYTHON_BIN="$PYTHON_BIN" GPU="$GPU" LOG_DIR="$LOG_DIR" RUN_TAG="$RUN_TAG" METHOD="alpha_delta" \
  bash scripts/run_method_instance_step100_pipeline.sh
) 2>&1 | tee "${RUN_DIR}/alpha_delta_pipeline.log" &
PID_ALPHA=$!

(
  env PYTHON_BIN="$PYTHON_BIN" GPU="$GPU" LOG_DIR="$LOG_DIR" RUN_TAG="$RUN_TAG" METHOD="speed" \
  bash scripts/run_method_instance_step100_pipeline.sh
) 2>&1 | tee "${RUN_DIR}/speed_pipeline.log" &
PID_SPEED=$!

wait "$PID_ALPHA"
wait "$PID_SPEED"

echo
echo "✅ Parallel single-GPU pipeline finished"
echo "[INFO] logs saved under ${RUN_DIR}"
echo "[INFO] coco summaries:"
echo "  logs/Alpha_delta_skipretain_g4_keep10/instance/step_100/summary_coco_metrics.csv"
echo "  logs/Speed_skipretain_g4_keep10/instance/step_100/summary_coco_metrics.csv"
echo "[INFO] retain20 summaries:"
echo "  logs/Alpha_delta_skipretain_g4_keep10/instance/step_100/summary_retain20_metrics.csv"
echo "  logs/Speed_skipretain_g4_keep10/instance/step_100/summary_retain20_metrics.csv"
