#!/bin/bash

# Concept Ablation step100 coco evaluation

erase_type="instance"
save_root="logs/ConceptAblation_sequential"
step_id=100
step_name=$(printf "step_%03d" "$step_id")
root_path="${save_root}/${erase_type}/${step_name}"
gpu=1

# 检查目录是否存在
if [ ! -d "$root_path" ]; then
  echo "[ERROR] Directory not found: $root_path"
  exit 1
fi

echo "======================================"
echo "[EVAL] Concept Ablation step100 coco"
echo "[EVAL] root_path: ${root_path}"

CUDA_VISIBLE_DEVICES=$gpu python src/clip_score_cal.py \
  --contents "coco" \
  --root_path "$root_path"

echo "======================================"
echo "[SUMMARIZE] Creating summary CSV"

python scripts/summarize_record_metrics.py \
  --root-path "$root_path" \
  --contents "coco" \
  --output-csv "${root_path}/summary_coco_metrics.csv"

echo "✅ Done: Concept Ablation step100 coco evaluation"