#!/bin/bash

set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
save_root="${SAVE_ROOT:-logs/Alpha_delta_skipretain_g4_keep10}"
params="${PARAMS:-V}"
aug_num="${AUG_NUM:-10}"
threshold="${THRESHOLD:-1e-1}"
delta_coef="${DELTA_COEF:-0.90}"
eta="${ETA:-1}"
erase_type="instance"
anchor=" "
csv_path="data/${erase_type}.csv"
GROUP_SIZE=4
NUM_STEPS=100
START_STEP="${START_STEP:-1}"
GPU="${GPU:-0}"
KEEP_STEPS=(10 20 30 40 50 60 70 80 90 100)

root_path="${save_root}"
mkdir -p "$root_path"
config_file="${root_path}/config.txt"
touch "$config_file"

{
  echo "=============================="
  echo "alpha_delta | skip retain 201-600 | 4 concepts per step"
  echo "run_time: $(date '+%Y-%m-%d %H:%M:%S')"
  echo "erase_type: $erase_type"
  echo "params: $params"
  echo "aug_num: $aug_num"
  echo "threshold: $threshold"
  echo "delta_coef: $delta_coef"
  echo "eta: $eta"
  echo "group_size: $GROUP_SIZE"
  echo "num_steps: $NUM_STEPS"
  echo "keep_steps: ${KEEP_STEPS[*]}"
  echo "save_root: $save_root"
  echo "=============================="
} >> "$config_file"

mapfile -t instances < <(
  "$PYTHON_BIN" - <<'PY'
import pandas as pd

GROUP_SIZE = 4
NUM_STEPS = 100

df = pd.read_csv("data/instance.csv")
if "id" not in df.columns or "concept" not in df.columns:
    raise ValueError("instance.csv 必须包含 id 和 concept 两列")

df = df.sort_values("id").copy()
df["concept"] = df["concept"].fillna("").astype(str).str.strip()
df = df[df["concept"] != ""]
targets = df.loc[~df["id"].between(201, 600), "concept"].tolist()
need_total = GROUP_SIZE * NUM_STEPS

if len(targets) < need_total:
    raise ValueError(f"可用于 target 的 concept 只有 {len(targets)} 个，不足 {need_total} 个")

for x in targets[:need_total]:
    print(x)
PY
)

TOTAL=${#instances[@]}
NEED_TOTAL=$((GROUP_SIZE * NUM_STEPS))
if [ "$TOTAL" -lt "$NEED_TOTAL" ]; then
  echo "[ERROR] target concept 少于 $NEED_TOTAL 个，当前只有 $TOTAL 个"
  exit 1
fi

should_keep_step() {
  local step="$1"
  for keep in "${KEEP_STEPS[@]}"; do
    if [ "$step" -eq "$keep" ]; then
      return 0
    fi
  done
  return 1
}

cleanup_step_if_needed() {
  local step="$1"
  if [ "$step" -le 0 ]; then
    return 0
  fi
  if should_keep_step "$step"; then
    return 0
  fi

  local step_name
  step_name=$(printf "step_%03d" "$step")
  local step_dir="${save_root}/${erase_type}/${step_name}"
  if [ -d "$step_dir" ]; then
    echo "[CLEANUP] removing ${step_dir}"
    rm -rf "$step_dir"
  fi
}

for ((step=START_STEP; step<=NUM_STEPS; step++)); do
  start=$(( (step - 1) * GROUP_SIZE ))
  current_group=("${instances[@]:start:GROUP_SIZE}")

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

  CUDA_VISIBLE_DEVICES=$GPU "$PYTHON_BIN" Alpha_delta.py \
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

  cleanup_step_if_needed "$((step - 1))"
done

echo "✅ Done: alpha_delta sequential erase"
