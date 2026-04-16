#!/bin/bash

set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-/home/lzh/anaconda3/envs/SPEED/bin/python}"
METHOD="${METHOD:?METHOD is required: alpha_delta or speed}"
GPU="${GPU:?GPU is required}"
NUM_SAMPLES="${NUM_SAMPLES:-5}"
BATCH_SIZE="${BATCH_SIZE:-1}"
EXPECTED_IMAGES="${EXPECTED_IMAGES:-50}"

case "$METHOD" in
  alpha_delta)
    SAVE_ROOT="${SAVE_ROOT:-logs/Alpha_delta_skipretain_g4_keep10}"
    ;;
  speed)
    SAVE_ROOT="${SAVE_ROOT:-logs/Speed_skipretain_g4_keep10}"
    ;;
  *)
    echo "[ERROR] unknown METHOD=${METHOD}. expected alpha_delta or speed"
    exit 1
    ;;
esac

EDIT_CKPT="${SAVE_ROOT}/instance/step_100/weight.pt"
if [ ! -f "$EDIT_CKPT" ]; then
  echo "[ERROR] checkpoint not found: $EDIT_CKPT"
  exit 1
fi

mapfile -t RETAIN_CONCEPTS < <(
  "$PYTHON_BIN" - <<'PY'
import pandas as pd

df = pd.read_csv("data/instance.csv")
if "id" not in df.columns or "concept" not in df.columns:
    raise ValueError("instance.csv 必须包含 id 和 concept 两列")

df = df.sort_values("id").copy()
df["concept"] = df["concept"].fillna("").astype(str).str.strip()
df = df[(df["id"] >= 201) & (df["id"] <= 220)]
concepts = [x for x in df["concept"].tolist() if x]

if len(concepts) != 20:
    raise ValueError(f"期望读取 20 个 retain concept，实际读取到 {len(concepts)} 个")

for concept in concepts:
    print(concept)
PY
)

echo "[INFO] method = ${METHOD}"
echo "[INFO] gpu = ${GPU}"
echo "[INFO] save root = ${SAVE_ROOT}/instance/step_100"
echo "[INFO] batch size = ${BATCH_SIZE}"
echo "[INFO] num samples = ${NUM_SAMPLES}"

for concept in "${RETAIN_CONCEPTS[@]}"; do
  out_dir="${SAVE_ROOT}/instance/step_100/${concept}/edit"
  existing=0
  if [ -d "$out_dir" ]; then
    existing=$(find "$out_dir" -maxdepth 1 -name '*.png' | wc -l)
  fi

  if [ "$existing" -ge "$EXPECTED_IMAGES" ]; then
    echo "[SKIP] concept=${concept} already complete (${existing})"
    continue
  fi

  echo "[RUN] concept=${concept} existing=${existing} -> target=${EXPECTED_IMAGES}"
  CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON_BIN" sample.py \
    --save_root "${SAVE_ROOT}/instance" \
    --erase_type "instance" \
    --target_concept "step_100" \
    --contents "$concept" \
    --mode "edit" \
    --num_samples "$NUM_SAMPLES" \
    --batch_size "$BATCH_SIZE" \
    --edit_ckpt "$EDIT_CKPT"
done

echo "✅ retain20 resume finished for ${METHOD}"
