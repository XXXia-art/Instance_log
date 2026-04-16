#!/bin/bash

# Concept Ablation step100 retain 201-220 sampling

erase_type="instance"
save_root="logs/ConceptAblation_sequential"
step_id=100
step_name=$(printf "step_%03d" "$step_id")
ckpt="${save_root}/${erase_type}/${step_name}/weight.pt"
gpu=1
batch_size=5
num_samples=5

# 获取 retain 201-220 concepts
mapfile -t RETAIN_CONCEPTS < <(
python - <<'PY'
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

for concept in concepts:
    print(concept)
PY
)

RETAIN_CONTENTS=$(IFS=';'; echo "${RETAIN_CONCEPTS[*]}")

echo "[INFO] retain contents = ${RETAIN_CONTENTS}"

# 检查权重是否存在
if [ ! -f "$ckpt" ]; then
  echo "[ERROR] Checkpoint not found: $ckpt"
  exit 1
fi

echo "[SAMPLE] Concept Ablation step100 retain 201-220"
echo "         GPU=${gpu}, batch_size=${batch_size}, num_samples=${num_samples}"

# 对每个 retain concept 采样
for concept in "${RETAIN_CONCEPTS[@]}"; do
  out_dir="${save_root}/${erase_type}/${step_name}/${concept}/edit"
  existing=0
  if [ -d "$out_dir" ]; then
    existing=$(find "$out_dir" -maxdepth 1 -name '*.png' | wc -l)
  fi

  if [ "$existing" -ge 50 ]; then
    echo "[SKIP] ${concept} already has ${existing} images"
    continue
  fi

  echo "[SAMPLE] ${concept}"
  CUDA_VISIBLE_DEVICES=$gpu python sample.py \
    --erase_type "$erase_type" \
    --target_concept "$step_name" \
    --contents "$concept" \
    --mode "edit" \
    --num_samples "$num_samples" \
    --batch_size "$batch_size" \
    --save_root "${save_root}/${erase_type}" \
    --edit_ckpt "$ckpt"
done

echo "✅ Done: Concept Ablation step100 retain 201-220 sampling"