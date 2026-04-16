#!/bin/bash

set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-/home/lzh/anaconda3/envs/SPEED/bin/python}"
SAVE_ROOT="${SAVE_ROOT:-logs/RECE_2step}"
TRAIN_SCRIPT="${TRAIN_SCRIPT:-scripts/tra_instance_rece.sh}"
GPU="${GPU:-1}"

log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"
}

log "rece training start on GPU ${GPU}"
env PYTHON_BIN="$PYTHON_BIN" GPU="$GPU" SAVE_ROOT="$SAVE_ROOT" \
  bash "$TRAIN_SCRIPT"

log "rece training finished"
log "step_100 eval start on GPU ${GPU}"
env PYTHON_BIN="$PYTHON_BIN" SAVE_ROOT="$SAVE_ROOT" GPU="$GPU" \
  bash scripts/run_rece_step100_eval.sh

log "rece step_100 pipeline finished"
