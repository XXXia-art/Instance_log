#!/bin/bash

set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-/home/lzh/anaconda3/envs/SPEED/bin/python}"
TRAIN_GPU="${TRAIN_GPU:-1}"
COCO_GPU="${COCO_GPU:-2}"
RETAIN_GPU="${RETAIN_GPU:-3}"
SAVE_ROOT="${SAVE_ROOT:-logs/UCE_1step}"
TRAIN_SCRIPT="${TRAIN_SCRIPT:-scripts/tra_instance_uce.sh}"
ERASE_TYPE="instance"
STEP_LIST=(10 20 30 40 50 60 70 80 90 100)
RETAIN20_CSV="${SAVE_ROOT}/${ERASE_TYPE}/summary_retain20_keep10_metrics.csv"
COCO_CSV="${SAVE_ROOT}/${ERASE_TYPE}/summary_coco_keep10_metrics.csv"
RETAIN20_CONTENTS=""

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

RETAIN20_CONTENTS="$(build_retain20_contents)"

log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"
}

run_train() {
  log "train start on GPU ${TRAIN_GPU}"
  env PYTHON_BIN="$PYTHON_BIN" GPU="$TRAIN_GPU" SAVE_ROOT="$SAVE_ROOT" \
    bash "$TRAIN_SCRIPT"
  log "train finished"
}

prune_checkpoints() {
  log "prune checkpoints: keep steps ${STEP_LIST[*]}"
  for step_dir in "${SAVE_ROOT}/${ERASE_TYPE}"/step_*; do
    [ -d "$step_dir" ] || continue
    step_name="$(basename "$step_dir")"
    step_num="${step_name#step_}"
    step_num=$((10#$step_num))
    keep=0
    for step in "${STEP_LIST[@]}"; do
      if [ "$step_num" -eq "$step" ]; then
        keep=1
        break
      fi
    done
    if [ "$keep" -eq 0 ]; then
      log "remove ${step_dir}"
      rm -rf "$step_dir"
    fi
  done
}

run_coco_pipeline() {
  log "coco pipeline start on GPU ${COCO_GPU}"
  for step in "${STEP_LIST[@]}"; do
    step_name=$(printf "step_%03d" "$step")
    step_root="${SAVE_ROOT}/${ERASE_TYPE}/${step_name}"
    edit_ckpt="${step_root}/weight.safetensors"

    if [ ! -f "$edit_ckpt" ]; then
      echo "[ERROR] missing checkpoint: $edit_ckpt"
      exit 1
    fi

    log "coco sample ${step_name}"
    CUDA_VISIBLE_DEVICES="$COCO_GPU" "$PYTHON_BIN" sample2.py \
      --erase_type "$ERASE_TYPE" \
      --contents "coco" \
      --mode "edit" \
      --num_samples 1 \
      --batch_size 40 \
      --save_root "$step_root" \
      --edit_ckpt "$edit_ckpt"

    log "coco eval ${step_name}"
    CUDA_VISIBLE_DEVICES="$COCO_GPU" "$PYTHON_BIN" src/clip_score_cal.py \
      --contents "coco" \
      --root_path "$step_root"

    log "coco summarize ${step_name}"
    "$PYTHON_BIN" scripts/summarize_record_metrics.py \
      --root-path "$step_root" \
      --contents "coco" \
      --output-csv "${step_root}/summary_coco_metrics.csv"
  done

  log "coco aggregate summary"
  "$PYTHON_BIN" scripts/summarize_record_metrics.py \
    --root-path "${SAVE_ROOT}/${ERASE_TYPE}" \
    --contents "coco" \
    --output-csv "$COCO_CSV"

  log "coco pipeline finished"
}

run_retain20_pipeline() {
  log "retain20 pipeline start on GPU ${RETAIN_GPU}"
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

  for step in "${STEP_LIST[@]}"; do
    step_name=$(printf "step_%03d" "$step")
    step_root="${SAVE_ROOT}/${ERASE_TYPE}/${step_name}"
    edit_ckpt="${step_root}/weight.safetensors"

    if [ ! -f "$edit_ckpt" ]; then
      echo "[ERROR] missing checkpoint: $edit_ckpt"
      exit 1
    fi

    for concept in "${RETAIN_CONCEPTS[@]}"; do
      out_dir="${step_root}/${concept}/edit"
      existing=0
      if [ -d "$out_dir" ]; then
        existing=$(find "$out_dir" -maxdepth 1 -name '*.png' | wc -l)
      fi

      if [ "$existing" -ge 50 ]; then
        log "retain20 skip ${step_name} ${concept} (${existing})"
        continue
      fi

      log "retain20 sample ${step_name} ${concept}"
      CUDA_VISIBLE_DEVICES="$RETAIN_GPU" "$PYTHON_BIN" sample.py \
        --save_root "${SAVE_ROOT}/${ERASE_TYPE}" \
        --erase_type "$ERASE_TYPE" \
        --target_concept "$step_name" \
        --contents "$concept" \
        --mode "edit" \
        --num_samples 5 \
        --batch_size 5 \
        --edit_ckpt "$edit_ckpt"
    done

    log "retain20 eval ${step_name}"
    CUDA_VISIBLE_DEVICES="$RETAIN_GPU" "$PYTHON_BIN" src/clip_score_cal.py \
      --contents "$RETAIN20_CONTENTS" \
      --root_path "$step_root" \
      --pretrained_path "data/pretrain/${ERASE_TYPE}"

    log "retain20 summarize ${step_name}"
    "$PYTHON_BIN" scripts/summarize_record_metrics.py \
      --root-path "$step_root" \
      --contents "$RETAIN20_CONTENTS" \
      --output-csv "${step_root}/summary_retain20_metrics.csv"
  done

  log "retain20 aggregate summary"
  "$PYTHON_BIN" scripts/summarize_record_metrics.py \
    --root-path "${SAVE_ROOT}/${ERASE_TYPE}" \
    --contents "$RETAIN20_CONTENTS" \
    --output-csv "$RETAIN20_CSV"

  log "retain20 pipeline finished"
}

main() {
  mkdir -p "${SAVE_ROOT}/${ERASE_TYPE}"

  log "save_root=${SAVE_ROOT}"
  log "train_gpu=${TRAIN_GPU} coco_gpu=${COCO_GPU} retain_gpu=${RETAIN_GPU}"
  log "step_list=${STEP_LIST[*]}"

  run_train
  prune_checkpoints

  run_coco_pipeline &
  PID_COCO=$!

  run_retain20_pipeline &
  PID_RETAIN=$!

  wait "$PID_COCO"
  wait "$PID_RETAIN"

  log "all pipelines finished"
  log "coco summary csv: ${COCO_CSV}"
  log "retain20 summary csv: ${RETAIN20_CSV}"
}

main "$@"
