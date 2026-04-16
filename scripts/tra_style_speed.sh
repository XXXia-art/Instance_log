#!/bin/bash

params="V"
aug_num=10
save_root="logs/Speed_1step"
erase_type="style"
anchor="art"
csv_path="data/${erase_type}.csv"
GROUP_SIZE=1
NUM_STEPS=100
GPU=0

root_path="${save_root}"
mkdir -p "$root_path"
config_file="${root_path}/config.txt"
touch "$config_file"

{
  echo "=============================="
  echo "speed, 每步编辑1个style，共100步"
  echo "run_time: $(date '+%Y-%m-%d %H:%M:%S')"
  echo "erase_type: $erase_type"
  echo "params: $params"
  echo "aug_num: $aug_num"
  echo "group_size: $GROUP_SIZE"
  echo "num_steps: $NUM_STEPS"
  echo "gpu: $GPU"
  echo "=============================="
} >> "$config_file"

# 从 style.csv 读取前 100 个 concept
mapfile -t concepts < <(
  python - <<'PY'
import pandas as pd

df = pd.read_csv("data/style.csv")
if "id" not in df.columns or "concept" not in df.columns:
    raise ValueError("style.csv 必须包含 id 和 concept 两列")

df = df.sort_values("id")
concepts = df["concept"].dropna().astype(str).tolist()

concepts = concepts[:100]

for x in concepts:
    print(x)
PY
)

TOTAL=${#concepts[@]}
if [ "$TOTAL" -lt 100 ]; then
  echo "[ERROR] style.csv 中可用 concept 少于 100 个，当前只有 $TOTAL 个"
  exit 1
fi

for ((step=1; step<=NUM_STEPS; step++)); do
  start=$(( (step - 1) * GROUP_SIZE ))
  group=("${concepts[@]:start:GROUP_SIZE}")

  if [ "${#group[@]}" -eq 0 ]; then
    echo "[INFO] empty group at step ${step}, stopping."
    break
  fi

  targets=$(printf "%s, " "${group[@]}")
  targets=${targets%, }

  step_name=$(printf "step_%03d" "$step")

  echo "[TRAIN] ${step_name}"
  echo "        targets = ${targets}"

  EXTRA_ARGS=()
  if [ "$step" -gt 1 ]; then
    prev_step=$(printf "step_%03d" "$((step - 1))")
    EXTRA_ARGS+=(--edit_ckpt "${save_root}/${erase_type}/${prev_step}/weight.pt")
  fi

  CUDA_VISIBLE_DEVICES=$GPU python speed.py \
    --target_concepts "$targets" \
    --anchor_concepts "$anchor" \
    --retain_path "$csv_path" \
    --heads "concept" \
    --save_path "${save_root}/${erase_type}/${step_name}" \
    --params "$params" \
    --aug_num "$aug_num" \
    "${EXTRA_ARGS[@]}"
done

echo "✅ Done: sequential erase, 1 style per step, 100 steps"