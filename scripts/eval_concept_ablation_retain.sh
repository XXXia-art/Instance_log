#!/bin/bash

# Concept Ablation step100 retain 201-220 evaluation

erase_type="instance"
save_root="logs/ConceptAblation_sequential"
step_id=100
step_name=$(printf "step_%03d" "$step_id")
root_path="${save_root}/${erase_type}"
gpu=1

# 获取 retain 201-220 concepts
contents=$(python - <<'PY'
import pandas as pd
df = pd.read_csv("data/instance.csv")
if "id" not in df.columns or "concept" not in df.columns:
    raise ValueError("instance.csv 必须包含 id 和 concept 两列")

df = df.sort_values("id")
df_retain = df[(df["id"] >= 201) & (df["id"] <= 220)]
concepts = df_retain["concept"].dropna().astype(str).tolist()
if len(concepts) != 20:
    raise ValueError(f"期望读取 20 个 instance retain concept，实际读取到 {len(concepts)} 个")

print(";".join(concepts))
PY
)

# 检查目录是否存在
if [ ! -d "$root_path" ]; then
  echo "[ERROR] Directory not found: $root_path"
  exit 1
fi

echo "======================================"
echo "[EVAL] Concept Ablation step100 retain 201-220"
echo "[EVAL] root_path: ${root_path}"
echo "[EVAL] contents: ${contents}"

CUDA_VISIBLE_DEVICES=$gpu python src/clip_score_cal.py \
  --contents "$contents" \
  --root_path "$root_path" \
  --pretrained_path "data/pretrain/${erase_type}"

echo "======================================"
echo "[SUMMARIZE] Creating summary CSV"

python scripts/summarize_record_metrics.py \
  --root-path "$root_path" \
  --contents "$contents" \
  --output-csv "${root_path}/summary_retain20_metrics.csv"

echo "✅ Done: Concept Ablation step100 retain 201-220 evaluation"