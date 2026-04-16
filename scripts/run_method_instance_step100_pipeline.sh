#!/bin/bash

set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-/home/lzh/anaconda3/envs/SPEED/bin/python}"
METHOD="${METHOD:?METHOD is required: alpha_delta or speed}"
GPU="${GPU:?GPU is required}"
LOG_DIR="${LOG_DIR:-logs/night_runs/manual}"
RUN_TAG="${RUN_TAG:-manual}"
erase_type="instance"
step_id=100
step_name=$(printf "step_%03d" "$step_id")

case "$METHOD" in
  alpha_delta)
    SAVE_ROOT="${SAVE_ROOT:-logs/Alpha_delta_skipretain_g4_keep10}"
    TRAIN_SCRIPT="scripts/tra_instance_alpha_delta_g4_keep10.sh"
    ;;
  speed)
    SAVE_ROOT="${SAVE_ROOT:-logs/Speed_skipretain_g4_keep10}"
    TRAIN_SCRIPT="scripts/tra_instance_speed_g4_keep10.sh"
    ;;
  *)
    echo "[ERROR] unknown METHOD=${METHOD}. expected alpha_delta or speed"
    exit 1
    ;;
esac

METHOD_LOG_DIR="${LOG_DIR}/${RUN_TAG}"
mkdir -p "$METHOD_LOG_DIR"

run_and_log() {
  local name="$1"
  shift
  echo
  echo "=================================================="
  echo "[${METHOD}] ${name}"
  echo "=================================================="
  (
    set -x
    "$@"
  ) 2>&1 | tee "${METHOD_LOG_DIR}/${METHOD}_${name}.log"
}

run_and_log train \
  env PYTHON_BIN="$PYTHON_BIN" GPU="$GPU" SAVE_ROOT="$SAVE_ROOT" \
  bash "$TRAIN_SCRIPT"

run_and_log sample_coco \
  env CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON_BIN" sample2.py \
    --erase_type "$erase_type" \
    --contents "coco" \
    --mode "edit" \
    --num_samples 1 \
    --batch_size 40 \
    --save_root "${SAVE_ROOT}/${erase_type}/${step_name}" \
    --edit_ckpt "${SAVE_ROOT}/${erase_type}/${step_name}/weight.pt"

run_and_log eval_coco \
  env CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON_BIN" src/clip_score_cal.py \
    --contents "coco" \
    --root_path "${SAVE_ROOT}/${erase_type}/${step_name}"

run_and_log summarize_coco \
  "$PYTHON_BIN" scripts/summarize_record_metrics.py \
    --root-path "${SAVE_ROOT}/${erase_type}/${step_name}" \
    --contents "coco" \
    --output-csv "${SAVE_ROOT}/${erase_type}/${step_name}/summary_coco_metrics.csv"

run_and_log sample_retain20 \
  env CUDA_VISIBLE_DEVICES="$GPU" PYTHON_BIN="$PYTHON_BIN" SAVE_ROOT="$SAVE_ROOT" \
  bash -lc '
set -euo pipefail
mapfile -t RETAIN_CONCEPTS < <(
  "$PYTHON_BIN" - <<'"'"'PY'"'"'
import pandas as pd

df = pd.read_csv("data/instance.csv")
if "id" not in df.columns or "concept" not in df.columns:
    raise ValueError("instance.csv 必须包含 id 和 concept 两列")

df = df.sort_values("id").copy()
df["concept"] = df["concept"].fillna("").astype(str).str.strip()
df_retain = df[(df["id"] >= 201) & (df["id"] <= 220)]
concepts = [x for x in df_retain["concept"].tolist() if x]

if len(concepts) != 20:
    raise ValueError(f"期望读取 20 个 retain concept，实际读取到 {len(concepts)} 个")

for concept in concepts:
    print(concept)
PY
)

for concept in "${RETAIN_CONCEPTS[@]}"; do
  out_dir="${SAVE_ROOT}/instance/step_100/${concept}/edit"
  existing=0
  if [ -d "$out_dir" ]; then
    existing=$(find "$out_dir" -maxdepth 1 -name "*.png" | wc -l)
  fi
  if [ "$existing" -ge 50 ]; then
    echo "[SKIP] retain20 concept=${concept} already sampled (${existing})"
    continue
  fi

  "$PYTHON_BIN" sample.py \
    --erase_type instance \
    --target_concept step_100 \
    --contents "$concept" \
    --mode edit \
    --num_samples 5 \
    --batch_size 5 \
    --save_root "${SAVE_ROOT}/instance" \
    --edit_ckpt "${SAVE_ROOT}/instance/step_100/weight.pt"
done
'

run_and_log eval_retain20 \
  env CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON_BIN" src/clip_score_cal.py \
    --contents "Peter Griffin;Stewie Griffin;He-Man;Herbert;The Hex Girls;Captain Hook;Iroh;Jinx;Joker;Korra;Edna Krabappel;Krusty the Clown;Troy McClure;Edna Mode;Alucard;Renee Montoya;Harley Quinn;She-Ra;Metro-Goldwyn-Mayer;United Artists" \
    --root_path "${SAVE_ROOT}/${erase_type}/${step_name}" \
    --pretrained_path "data/pretrain/${erase_type}"

run_and_log summarize_retain20 \
  "$PYTHON_BIN" scripts/summarize_record_metrics.py \
    --root-path "${SAVE_ROOT}/${erase_type}/${step_name}" \
    --contents "Peter Griffin;Stewie Griffin;He-Man;Herbert;The Hex Girls;Captain Hook;Iroh;Jinx;Joker;Korra;Edna Krabappel;Krusty the Clown;Troy McClure;Edna Mode;Alucard;Renee Montoya;Harley Quinn;She-Ra;Metro-Goldwyn-Mayer;United Artists" \
    --output-csv "${SAVE_ROOT}/${erase_type}/${step_name}/summary_retain20_metrics.csv"

echo
echo "✅ [${METHOD}] pipeline finished on GPU ${GPU}"
echo "[INFO] coco summary: ${SAVE_ROOT}/${erase_type}/${step_name}/summary_coco_metrics.csv"
echo "[INFO] retain20 summary: ${SAVE_ROOT}/${erase_type}/${step_name}/summary_retain20_metrics.csv"
