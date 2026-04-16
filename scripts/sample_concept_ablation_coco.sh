#!/bin/bash

# Concept Ablation step100 coco sampling

erase_type="instance"
save_root="logs/ConceptAblation_sequential"
step_id=100
step_name=$(printf "step_%03d" "$step_id")
ckpt="${save_root}/${erase_type}/${step_name}/weight.pt"
gpu=1  # 使用 GPU 1，避免 GPU 0 满载
batch_size=40
num_samples=1

# 检查权重是否存在
if [ ! -f "$ckpt" ]; then
  echo "[ERROR] Checkpoint not found: $ckpt"
  exit 1
fi

echo "[SAMPLE] Concept Ablation step100 coco sampling"
echo "         GPU=${gpu}, batch_size=${batch_size}"

CUDA_VISIBLE_DEVICES=$gpu python sample2.py \
  --erase_type "$erase_type" \
  --contents "coco" \
  --mode "edit" \
  --num_samples "$num_samples" \
  --batch_size "$batch_size" \
  --save_root "${save_root}/${erase_type}/${step_name}" \
  --edit_ckpt "$ckpt"

echo "✅ Done: Concept Ablation step100 coco sampling"