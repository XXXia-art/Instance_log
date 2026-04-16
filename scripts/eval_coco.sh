#!/bin/bash

erase_type="instance"
GPU=0

METHOD_ROOTS=(
  "logs/Alphaedit_1step"
  "logs/Speed_1step"
  "logs/Alpha_delta_1step"
  # "logs/Speed"
  # "logs/Alphaedit"
  # "logs/Alpha_delta"
  # "logs/Alpha_delta_noise"
  # "logs/Speed_delta"
)

for save_root in "${METHOD_ROOTS[@]}"; do
  method_name=$(basename "$save_root")
  root_path="${save_root}/${erase_type}"

  if [ ! -d "$root_path" ]; then
    echo "[SKIP] ${method_name} not found: ${root_path}"
    continue
  fi

  echo "======================================"
  echo "[EVAL] method: ${method_name}"
  echo "[EVAL] root_path: ${root_path}"

  CUDA_VISIBLE_DEVICES=$GPU python src/clip_score_cal.py \
    --contents "coco" \
    --root_path "$root_path"
done

echo "✅ Done: multi-method clip score evaluation"