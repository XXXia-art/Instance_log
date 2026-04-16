#!/bin/bash

erase_type="instance"


METHOD_ROOTS=(
  "logs/Alpha_delta_095"
  # "logs/Alphaedit_1step"
  # "logs/Speed_1step"
  # "logs/Alpha_delta_1step"
)

STEPS=(100)

EVAL_GPUS=(0 2)
NUM_EVAL_GPUS=${#EVAL_GPUS[@]}
EVAL_BATCH_SIZE=40

job_idx=0

for save_root in "${METHOD_ROOTS[@]}"; do
  method_name=$(basename "$save_root")

  for step_id in "${STEPS[@]}"; do
    step_name=$(printf "step_%03d" "$step_id")
    ckpt="${save_root}/${erase_type}/${step_name}/weight.pt"

    # 如果该 step 没训练完，直接跳过
    if [ ! -f "$ckpt" ]; then
      echo "[SKIP] method=${method_name}  step=${step_name} not found"
      continue
    fi

    gpu=${EVAL_GPUS[$(( job_idx % NUM_EVAL_GPUS ))]}

    echo "[SAMPLE] method=${method_name}  step=${step_name}  GPU=${gpu}"

    CUDA_VISIBLE_DEVICES=$gpu python sample2.py \
      --erase_type "$erase_type" \
      --contents "coco" \
      --mode "edit" \
      --num_samples 1 \
      --batch_size "$EVAL_BATCH_SIZE" \
      --save_root "${save_root}/${erase_type}/${step_name}" \
      --edit_ckpt "$ckpt" &

    ((job_idx++))

    # 控制并行数 = GPU 数量
    if (( job_idx % NUM_EVAL_GPUS == 0 )); then
      wait
    fi
  done
done

wait
echo "✅ Sampling finished"