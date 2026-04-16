#!/bin/bash

set -euo pipefail

erase_type="instance"
save_root="logs/Alpha_delta"
step_id=100
step_name=$(printf "step_%03d" "$step_id")
ckpt="${save_root}/${erase_type}/${step_name}/weight.pt"

# ========== 多 GPU 设置 ==========
EVAL_GPUS=(0 1 2 3)
NUM_EVAL_GPUS=${#EVAL_GPUS[@]}

# ========== 采样参数 ==========
EVAL_BATCH_SIZE=5
num_samples=5

# 检查权重是否存在
if [ ! -f "$ckpt" ]; then
  echo "[ERROR] checkpoint not found: $ckpt"
  exit 1
fi

# 读取 retain 集合后 380 个：id 221 ~ 600
mapfile -t RETAIN_CONCEPTS < <(python - <<'PY'
import pandas as pd

df = pd.read_csv("data/instance.csv")
if "id" not in df.columns or "concept" not in df.columns:
    raise ValueError("instance.csv 必须包含 id 和 concept 两列")

df = df.sort_values("id")
df_retain = df[(df["id"] >= 221) & (df["id"] <= 600)]

concepts = df_retain["concept"].dropna().astype(str).tolist()

if len(concepts) != 380:
    print(f"[ERROR] 期望读取 380 个 retain concept，实际读取到 {len(concepts)} 个", flush=True)
    raise SystemExit(1)

for c in concepts:
    print(c)
PY
)

echo "[INFO] total retain concepts = ${#RETAIN_CONCEPTS[@]}"
echo "[INFO] method = ${save_root}"
echo "[INFO] step = ${step_name}"

job_idx=0

for concept in "${RETAIN_CONCEPTS[@]}"; do
  gpu=${EVAL_GPUS[$(( job_idx % NUM_EVAL_GPUS ))]}

  echo "[SAMPLE] concept=${concept} GPU=${gpu}"

  CUDA_VISIBLE_DEVICES=$gpu python sample.py \
    --erase_type "$erase_type" \
    --target_concept "$step_name" \
    --contents "$concept" \
    --mode "edit,original" \
    --num_samples "$num_samples" \
    --batch_size "$EVAL_BATCH_SIZE" \
    --save_root "${save_root}/${erase_type}" \
    --edit_ckpt "$ckpt" &

  ((job_idx+=1))

  # 同时最多跑 NUM_EVAL_GPUS 个任务
  if (( job_idx % NUM_EVAL_GPUS == 0 )); then
    wait
  fi
done

wait
echo "✅ Retain sampling for 380 concepts finished"