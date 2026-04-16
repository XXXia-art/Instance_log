#!/bin/bash

set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-/home/lzh/anaconda3/envs/SPEED/bin/python}"
MODEL_ID="${MODEL_ID:-/home/lzh/xpz/model_weight/SD/models--CompVis--stable-diffusion-v1-4/snapshots/133a221b8aa7292a167afc5127cb63fb5005638b}"
save_root="${SAVE_ROOT:-logs/UCE_1step}"
erase_scale="${ERASE_SCALE:-1}"
preserve_scale="${PRESERVE_SCALE:-1}"
lamb="${LAMB:-0.5}"
erase_type="instance"
anchor=" "
GROUP_SIZE=2
NUM_STEPS=100
START_STEP="${START_STEP:-1}"
GPU="${GPU:-0}"

root_path="${save_root}"
mkdir -p "$root_path"
config_file="${root_path}/config.txt"
touch "$config_file"

{
  echo "=============================="
  echo "uce, 每步编辑2个instance，共100步"
  echo "run_time: $(date '+%Y-%m-%d %H:%M:%S')"
  echo "erase_type: $erase_type"
  echo "model_id: $MODEL_ID"
  echo "erase_scale: $erase_scale"
  echo "preserve_scale: $preserve_scale"
  echo "lamb: $lamb"
  echo "guide_concepts: ${anchor}"
  echo "group_size: $GROUP_SIZE"
  echo "num_steps: $NUM_STEPS"
  echo "save_root: $save_root"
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

PRESERVE_CONCEPTS=$(
  "$PYTHON_BIN" - <<'PY'
import pandas as pd

df = pd.read_csv("data/instance.csv")
if "id" not in df.columns or "concept" not in df.columns:
    raise ValueError("instance.csv 必须包含 id 和 concept 两列")

df = df.sort_values("id").copy()
df["concept"] = df["concept"].fillna("").astype(str).str.strip()
df = df[df["concept"] != ""]
retain = df.loc[df["id"].between(201, 600), "concept"].tolist()

if len(retain) != 400:
    raise ValueError(f"期望读取 400 个 retain concept，实际读取到 {len(retain)} 个")

print(";".join(retain))
PY
)

for ((step=START_STEP; step<=NUM_STEPS; step++)); do
  start=$(( (step - 1) * GROUP_SIZE ))
  current_group=("${instances[@]:start:GROUP_SIZE}")

  if [ "${#current_group[@]}" -eq 0 ]; then
    echo "[INFO] empty group at step ${step}, stopping."
    break
  fi

  current_targets=$(IFS=';'; echo "${current_group[*]}")
  step_name=$(printf "step_%03d" "$step")
  step_dir="${save_root}/${erase_type}/${step_name}"

  echo "[TRAIN] ${step_name}"
  echo "        new_targets = ${current_targets}"

  EXTRA_ARGS=()
  if [ "$step" -gt "$START_STEP" ]; then
    prev_step=$(printf "step_%03d" "$((step - 1))")
    EXTRA_ARGS+=(--edit_ckpt "${save_root}/${erase_type}/${prev_step}/weight.safetensors")
  fi

  CUDA_VISIBLE_DEVICES=$GPU "$PYTHON_BIN" uce.py \
    --edit_concepts "$current_targets" \
    --guide_concepts "$anchor" \
    --preserve_concepts "$PRESERVE_CONCEPTS" \
    --concept_type "object" \
    --model_id "$MODEL_ID" \
    --device "cuda:0" \
    --erase_scale "$erase_scale" \
    --preserve_scale "$preserve_scale" \
    --lamb "$lamb" \
    --expand_prompts "false" \
    --save_dir "$step_dir" \
    --exp_name "weight" \
    "${EXTRA_ARGS[@]}"
done

echo "✅ Done: uce sequential erase, 2 instances per step, 100 steps"
