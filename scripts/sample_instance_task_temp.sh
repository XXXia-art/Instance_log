#!/bin/bash

erase_type="instance"
csv_path="data/${erase_type}.csv"


METHOD_ROOTS=(
  # "logs/Alpha_delta_095"
  # "logs/Alphaedit_1step"
  "logs/Alpha_delta"
  # "logs/Speed_1step"
)

STEPS=(100)

EVAL_GPUS=(0 1 2)
NUM_EVAL_GPUS=${#EVAL_GPUS[@]}
EVAL_BATCH_SIZE=5
num_samples=5
RETAIN_CONTENTS=$(python - <<'PY'
import pandas as pd

df = pd.read_csv("data/instance.csv")
if "id" not in df.columns or "concept" not in df.columns:
    raise ValueError("instance.csv 必须包含 id 和 concept 两列")

df = df.sort_values("id")
df_retain = df[(df["id"] >= 201) & (df["id"] <= 220)]

concepts = df_retain["concept"].dropna().astype(str).tolist()

if len(concepts) != 20:
    print(f"[ERROR] 期望读取 20 个 retain concept，实际读取到 {len(concepts)} 个", flush=True)
    raise SystemExit(1)

print(";".join(concepts))
PY
)

echo "[INFO] retain contents = ${RETAIN_CONTENTS}"

job_idx=0

for save_root in "${METHOD_ROOTS[@]}"; do
  method_name=$(basename "$save_root")

  for step_id in "${STEPS[@]}"; do
    step_name=$(printf "step_%03d" "$step_id")
    ckpt="${save_root}/${erase_type}/${step_name}/weight.pt"

    # 如果该 step 没训练完，直接跳过
    if [ ! -f "$ckpt" ]; then
      echo "[SKIP] method=${method_name} step=${step_name} not found"
      continue
    fi

    gpu=${EVAL_GPUS[$(( job_idx % NUM_EVAL_GPUS ))]}

    echo "[SAMPLE] method=${method_name} step=${step_name} GPU=${gpu}"

    CUDA_VISIBLE_DEVICES=$gpu python sample.py \
      --erase_type "$erase_type" \
      --target_concept "$step_name" \
      --contents "$RETAIN_CONTENTS" \
      --mode "edit" \
      --num_samples "$num_samples" \
      --batch_size "$EVAL_BATCH_SIZE" \
      --save_root "${save_root}/${erase_type}"\
      --edit_ckpt "$ckpt" &

    ((job_idx++))

    # 控制并行数 = GPU 数量
    if (( job_idx % NUM_EVAL_GPUS == 0 )); then
      wait
    fi
  done
done

wait
echo "✅ Retain sampling finished"
