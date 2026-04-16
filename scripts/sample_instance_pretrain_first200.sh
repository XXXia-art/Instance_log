#!/bin/bash

set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-/home/lzh/anaconda3/envs/SPEED/bin/python}"
GPU_LIST="${GPU_LIST:-0}"
read -r -a GPUS <<< "$GPU_LIST"
NUM_GPUS=${#GPUS[@]}

SAVE_ROOT="data/pretrain"
TARGET_CONCEPT="instance"
ERASE_TYPE="instance"
CSV_PATH="data/instance.csv"
NUM_SAMPLES="${NUM_SAMPLES:-5}"
BATCH_SIZE="${BATCH_SIZE:-5}"
EXPECTED_IMAGES=50

mapfile -t CONCEPTS < <(
  "$PYTHON_BIN" - <<'PY'
import pandas as pd

df = pd.read_csv("data/instance.csv")
if "id" not in df.columns or "concept" not in df.columns:
    raise ValueError("instance.csv 必须包含 id 和 concept 两列")

df = df.sort_values("id").copy()
df["concept"] = df["concept"].fillna("").astype(str).str.strip()
concepts = [x for x in df["concept"].tolist() if x][:200]

if len(concepts) != 200:
    raise ValueError(f"期望读取前 200 个 concept，实际读取到 {len(concepts)} 个")

for concept in concepts:
    print(concept)
PY
)

echo "[INFO] total concepts = ${#CONCEPTS[@]}"
echo "[INFO] save root = ${SAVE_ROOT}/${TARGET_CONCEPT}"
echo "[INFO] num samples = ${NUM_SAMPLES}"
echo "[INFO] batch size = ${BATCH_SIZE}"
echo "[INFO] gpus = ${GPU_LIST}"

job_idx=0

for concept in "${CONCEPTS[@]}"; do
  out_dir="${SAVE_ROOT}/${TARGET_CONCEPT}/${concept}/original"
  existing=0
  if [ -d "$out_dir" ]; then
    existing=$(find "$out_dir" -maxdepth 1 -name '*.png' | wc -l)
  fi

  if [ "$existing" -ge "$EXPECTED_IMAGES" ]; then
    echo "[SKIP] concept=${concept} already exists (${existing})"
    continue
  fi

  gpu=${GPUS[$(( job_idx % NUM_GPUS ))]}
  echo "[SAMPLE] concept=${concept} GPU=${gpu}"

  CUDA_VISIBLE_DEVICES=$gpu "$PYTHON_BIN" sample.py \
    --save_root "$SAVE_ROOT" \
    --erase_type "$ERASE_TYPE" \
    --target_concept "$TARGET_CONCEPT" \
    --contents "$concept" \
    --mode "original" \
    --num_samples "$NUM_SAMPLES" \
    --batch_size "$BATCH_SIZE" &

  ((job_idx+=1))
  if (( job_idx % NUM_GPUS == 0 )); then
    wait
  fi
done

wait
echo "✅ Instance first-200 original sampling finished"
