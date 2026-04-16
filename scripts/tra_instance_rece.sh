#!/bin/bash

set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-/home/lzh/anaconda3/envs/SPEED/bin/python}"
SD_CKPT="${SD_CKPT:-/home/lzh/xpz/model_weight/SD/models--CompVis--stable-diffusion-v1-4/snapshots/133a221b8aa7292a167afc5127cb63fb5005638b}"
SAVE_ROOT="${SAVE_ROOT:-logs/RECE_2step}"
EMB_COMPUTING="${EMB_COMPUTING:-close_regzero}"
REG_ITEM="${REG_ITEM:-1st}"
REGULAR_SCALE="${REGULAR_SCALE:-1e-3}"
TECHNIQUE="${TECHNIQUE:-replace}"
ERASE_SCALE="${ERASE_SCALE:-1.0}"
PRESERVE_SCALE="${PRESERVE_SCALE:-0.1}"
LAMB="${LAMB:-0.1}"
SEED="${SEED:-0}"
DTYPE="${DTYPE:-float32}"
START_STEP="${START_STEP:-1}"
GPU="${GPU:-0}"

erase_type="instance"
anchor=" "
csv_path="data/${erase_type}.csv"
GROUP_SIZE=2
NUM_STEPS=100

root_path="${SAVE_ROOT}"
mkdir -p "$root_path"
config_file="${root_path}/config.txt"
touch "$config_file"

{
  echo "=============================="
  echo "rece, 每步编辑2个instance，共100步"
  echo "run_time: $(date '+%Y-%m-%d %H:%M:%S')"
  echo "erase_type: $erase_type"
  echo "sd_ckpt: $SD_CKPT"
  echo "emb_computing: $EMB_COMPUTING"
  echo "reg_item: $REG_ITEM"
  echo "regular_scale: $REGULAR_SCALE"
  echo "technique: $TECHNIQUE"
  echo "erase_scale: $ERASE_SCALE"
  echo "preserve_scale: $PRESERVE_SCALE"
  echo "lamb: $LAMB"
  echo "guide_concepts: ${anchor}"
  echo "prepend_uncond_retain: false"
  echo "group_size: $GROUP_SIZE"
  echo "num_steps: $NUM_STEPS"
  echo "seed: $SEED"
  echo "dtype: $DTYPE"
  echo "save_root: $SAVE_ROOT"
  echo "=============================="
} >> "$config_file"

mapfile -t instances < <(
  "$PYTHON_BIN" - <<'PY'
import pandas as pd

df = pd.read_csv("data/instance.csv")
if "id" not in df.columns or "concept" not in df.columns:
    raise ValueError("instance.csv 必须包含 id 和 concept 两列")

df = df.sort_values("id").copy()
df["concept"] = df["concept"].fillna("").astype(str).str.strip()
df = df[df["concept"] != ""]
concepts = df.loc[df["id"] <= 200, "concept"].tolist()

if len(concepts) < 200:
    raise ValueError(f"前 200 个 target concept 不足，当前只有 {len(concepts)} 个")

for x in concepts[:200]:
    print(x)
PY
)

TOTAL=${#instances[@]}
NEED_TOTAL=$((GROUP_SIZE * NUM_STEPS))
if [ "$TOTAL" -lt "$NEED_TOTAL" ]; then
  echo "[ERROR] target concept 少于 $NEED_TOTAL 个，当前只有 $TOTAL 个"
  exit 1
fi

for ((step=START_STEP; step<=NUM_STEPS; step++)); do
  start=$(( (step - 1) * GROUP_SIZE ))
  current_group=("${instances[@]:start:GROUP_SIZE}")

  if [ "${#current_group[@]}" -eq 0 ]; then
    echo "[INFO] empty group at step ${step}, stopping."
    break
  fi

  current_targets=$(IFS=';'; echo "${current_group[*]}")
  step_name=$(printf "step_%03d" "$step")
  step_dir="${SAVE_ROOT}/${erase_type}/${step_name}"

  echo "[TRAIN] ${step_name}"
  echo "        new_targets = ${current_targets}"

  EXTRA_ARGS=()
  if [ "$step" -gt 1 ]; then
    prev_step=$(printf "step_%03d" "$((step - 1))")
    EXTRA_ARGS+=(--edit_ckpt "${SAVE_ROOT}/${erase_type}/${prev_step}/weight.pt")
  fi

  CUDA_VISIBLE_DEVICES=$GPU "$PYTHON_BIN" rece_instance.py \
    --sd_ckpt "$SD_CKPT" \
    --target_concepts "$current_targets" \
    --guide_concepts "$anchor" \
    --retain_path "$csv_path" \
    --no_prepend_uncond_retain \
    --heads "concept" \
    --save_path "$step_dir" \
    --technique "$TECHNIQUE" \
    --emb_computing "$EMB_COMPUTING" \
    --reg_item "$REG_ITEM" \
    --regular_scale "$REGULAR_SCALE" \
    --erase_scale "$ERASE_SCALE" \
    --preserve_scale "$PRESERVE_SCALE" \
    --lamb "$LAMB" \
    --seed "$SEED" \
    --dtype "$DTYPE" \
    --device "cuda:0" \
    "${EXTRA_ARGS[@]}"

  # Clean up previous step's weight if not step 100
  if [ "$step" -gt 1 ] && [ "$((step - 1))" -ne 100 ]; then
    prev_step_dir="${SAVE_ROOT}/${erase_type}/${prev_step}"
    if [ -f "${prev_step_dir}/weight.pt" ]; then
      rm "${prev_step_dir}/weight.pt"
      echo "[CLEAN] Removed ${prev_step_dir}/weight.pt"
    fi
  fi
done

echo "✅ Done: rece sequential erase, 2 instances per step, 100 steps"
