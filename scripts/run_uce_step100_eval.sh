#!/bin/bash

set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-/home/lzh/anaconda3/envs/SPEED/bin/python}"
SAVE_ROOT="${SAVE_ROOT:-logs/UCE_1step}"
ERASE_TYPE="instance"
STEP_ID=100
STEP_NAME=$(printf "step_%03d" "$STEP_ID")
STEP_ROOT="${SAVE_ROOT}/${ERASE_TYPE}/${STEP_NAME}"
EDIT_CKPT="${STEP_ROOT}/weight.safetensors"
COCO_GPU="${COCO_GPU:-2}"
RETAIN_GPU="${RETAIN_GPU:-3}"

log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"
}

if [ ! -f "$EDIT_CKPT" ]; then
  echo "[ERROR] checkpoint not found: $EDIT_CKPT"
  exit 1
fi

build_retain20_contents() {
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

print(";".join(concepts))
PY
}

run_coco() {
  log "coco sample start on GPU ${COCO_GPU}"
  CUDA_VISIBLE_DEVICES="$COCO_GPU" "$PYTHON_BIN" sample2.py \
    --erase_type "$ERASE_TYPE" \
    --contents "coco" \
    --mode "edit" \
    --num_samples 1 \
    --batch_size 40 \
    --save_root "$STEP_ROOT" \
    --edit_ckpt "$EDIT_CKPT"

  log "coco eval start"
  CUDA_VISIBLE_DEVICES="$COCO_GPU" "$PYTHON_BIN" src/clip_score_cal.py \
    --contents "coco" \
    --root_path "$STEP_ROOT"

  log "coco summarize"
  "$PYTHON_BIN" scripts/summarize_record_metrics.py \
    --root-path "$STEP_ROOT" \
    --contents "coco" \
    --output-csv "${STEP_ROOT}/summary_coco_metrics.csv"

  log "coco finished"
}

run_retain20() {
  log "retain20 sample start on GPU ${RETAIN_GPU}"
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

  for concept in "${RETAIN_CONCEPTS[@]}"; do
    out_dir="${STEP_ROOT}/${concept}/edit"
    existing=0
    if [ -d "$out_dir" ]; then
      existing=$(find "$out_dir" -maxdepth 1 -name '*.png' | wc -l)
    fi
    if [ "$existing" -ge 50 ]; then
      log "retain20 skip ${concept} (${existing})"
      continue
    fi

    log "retain20 sample ${concept}"
    CUDA_VISIBLE_DEVICES="$RETAIN_GPU" "$PYTHON_BIN" sample.py \
      --save_root "${SAVE_ROOT}/${ERASE_TYPE}" \
      --erase_type "$ERASE_TYPE" \
      --target_concept "$STEP_NAME" \
      --contents "$concept" \
      --mode "edit" \
      --num_samples 5 \
      --batch_size 5 \
      --edit_ckpt "$EDIT_CKPT"
  done

  RETAIN20_CONTENTS="$(build_retain20_contents)"

  log "retain20 eval start"
  CUDA_VISIBLE_DEVICES="$RETAIN_GPU" "$PYTHON_BIN" src/clip_score_cal.py \
    --contents "$RETAIN20_CONTENTS" \
    --root_path "$STEP_ROOT" \
    --pretrained_path "data/pretrain/${ERASE_TYPE}"

  log "retain20 summarize"
  "$PYTHON_BIN" scripts/summarize_record_metrics.py \
    --root-path "$STEP_ROOT" \
    --contents "$RETAIN20_CONTENTS" \
    --output-csv "${STEP_ROOT}/summary_retain20_metrics.csv"

  log "retain20 finished"
}

main() {
  log "step root = ${STEP_ROOT}"
  log "edit ckpt = ${EDIT_CKPT}"
  log "coco_gpu = ${COCO_GPU}, retain_gpu = ${RETAIN_GPU}"

  run_coco &
  PID_COCO=$!

  run_retain20 &
  PID_RETAIN=$!

  wait "$PID_COCO"
  wait "$PID_RETAIN"

  log "all step_100 evaluations finished"
  log "coco summary: ${STEP_ROOT}/summary_coco_metrics.csv"
  log "retain20 summary: ${STEP_ROOT}/summary_retain20_metrics.csv"
}

main "$@"
