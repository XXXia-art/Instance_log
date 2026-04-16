#!/bin/bash

# Concept Ablation step100 evaluation pipeline
# Run after training completes

echo "======================================"
echo "Concept Ablation step100 Evaluation Pipeline"
echo "======================================"

# 1. COCO sampling
echo "[1/4] Running COCO sampling..."
bash scripts/sample_concept_ablation_coco.sh

# 2. COCO evaluation
echo "[2/4] Running COCO evaluation..."
bash scripts/eval_concept_ablation_coco.sh

# 3. Retain 201-220 sampling
echo "[3/4] Running retain 201-220 sampling..."
bash scripts/sample_concept_ablation_retain.sh

# 4. Retain 201-220 evaluation
echo "[4/4] Running retain 201-220 evaluation..."
bash scripts/eval_concept_ablation_retain.sh

echo "======================================"
echo "✅ All evaluations completed!"
echo "Check logs/ConceptAblation_sequential/instance/step_100/ for results"
echo "======================================"