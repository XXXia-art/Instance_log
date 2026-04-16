#!/bin/bash

save_root="logs/Alpha_delta_1step"
params="V"
aug_num=10
threshold="1e-1"
delta_coef="0.90"
eta="1"
erase_type="style"
anchor="art"
csv_path="data/${erase_type}.csv"
GROUP_SIZE=1
NUM_STEPS=100
START_STEP=1
GPU=1

root_path="${save_root}"
mkdir -p "$root_path"
config_file="${root_path}/config.txt"
touch "$config_file"

{
  echo "=============================="
  echo "alpha_delta, 每步编辑1个style, 每步都更新阈值"
  echo "run_time: $(date '+%Y-%m-%d %H:%M:%S')"
  echo "erase_type: $erase_type"
  echo "params: $params"
  echo "aug_num: $aug_num"
  echo "threshold: $threshold"
  echo "delta_coef: $delta_coef"
  echo "eta: $eta"
  echo "group_size: $GROUP_SIZE"
  echo "num_steps: $NUM_STEPS"
  echo "=============================="
} >> "$config_file"

# 从 style.csv 读取前 100 个 concept
mapfile -t styles < <(
  python - <<'PY'
import pandas as pd

df = pd.read_csv("data/style.csv")
if "id" not in df.columns or "concept" not in df.columns:
    raise ValueError("style.csv 必须包含 id 和 concept 两列")

df = df.sort_values("id")
concepts = df["concept"].dropna().astype(str).tolist()

# 100 步 * 每步 1 个 = 前 100 个
concepts = concepts[:100]

for x in concepts:
    print(x)
PY
)

TOTAL=${#styles[@]}
NEED_TOTAL=$((GROUP_SIZE * NUM_STEPS))
if [ "$TOTAL" -lt "$NEED_TOTAL" ]; then
  echo "[ERROR] style.csv 中可用 concept 少于 $NEED_TOTAL 个，当前只有 $TOTAL 个"
  exit 1
fi

for ((step=START_STEP; step<=NUM_STEPS; step++)); do
  start=$(( (step - 1) * GROUP_SIZE ))
  current_group=("${styles[@]:start:GROUP_SIZE}")

  if [ "${#current_group[@]}" -eq 0 ]; then
    echo "[INFO] empty group at step ${step}, stopping."
    break
  fi

  current_targets=$(printf "%s, " "${current_group[@]}")
  current_targets=${current_targets%, }

  step_name=$(printf "step_%03d" "$step")

  echo "[TRAIN] ${step_name}"
  echo "        new_targets = ${current_targets}"

  EXTRA_ARGS=()
  if [ "$step" -gt "$START_STEP" ]; then
    prev_step=$(printf "step_%03d" "$((step - 1))")
    EXTRA_ARGS+=(--edit_ckpt "${save_root}/${erase_type}/${prev_step}")
  fi

  CUDA_VISIBLE_DEVICES=$GPU python Alpha_delta.py \
    --target_concepts "$current_targets" \
    --anchor_concepts "$anchor" \
    --retain_path "$csv_path" \
    --heads "concept" \
    --save_path "${save_root}/${erase_type}/${step_name}" \
    --params "$params" \
    --aug_num "$aug_num" \
    --threshold "$threshold" \
    --delta_coef "$delta_coef" \
    --eta "$eta" \
    "${EXTRA_ARGS[@]}"
done

echo "✅ Done: alpha_delta sequential erase on style"