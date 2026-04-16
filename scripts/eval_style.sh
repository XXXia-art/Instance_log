#!/bin/bash

erase_type="style"
GPU=1

# 读取 style.csv 中 id=201~220 的 retain 集
contents=$(python - <<'PY'
import pandas as pd

df = pd.read_csv("data/style.csv")
if "id" not in df.columns or "concept" not in df.columns:
    raise ValueError("style.csv 必须包含 id 和 concept 两列")

df = df.sort_values("id")
df_retain = df[(df["id"] >= 201) & (df["id"] <= 220)]
concepts = df_retain["concept"].dropna().astype(str).tolist()

if len(concepts) != 20:
    raise ValueError(f"期望读取 20 个 style retain concept，实际读取到 {len(concepts)} 个")

print(";".join(concepts))
PY
)

# 对应生成 20 个 null
fid_target=$(python - <<'PY'
print(";".join(["null"] * 20))
PY
)

methods=(
  "logs/Alphaedit_1step"
  "logs/Alpha_delta_1step"
  "logs/Speed_1step"
)

run_eval_for_method () {
  local root_dir="$1"

  echo "======================================"
  echo "Running style retain evaluation"
  echo "method root_dir: ${root_dir}"
  echo "contents: ${contents}"

  CUDA_VISIBLE_DEVICES=$GPU python src/clip_score_cal.py \
    --contents "$contents" \
    --root_path "${root_dir}/${erase_type}" \
    --pretrained_path "data/pretrain/${erase_type}" 
}

for root_dir in "${methods[@]}"; do
  run_eval_for_method "$root_dir"
done

echo "All eval jobs finished!"
