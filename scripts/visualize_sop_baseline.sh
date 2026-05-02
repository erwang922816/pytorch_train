#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${1:-$PROJECT_DIR/data/Stanford_Online_Products}"
CKPT="${2:-$PROJECT_DIR/outputs/sop_resnet50_baseline/best.pth}"

cd "$PROJECT_DIR"

./venv/bin/python visualize_retrieval.py \
  --data-root "$DATA_ROOT" \
  --dataset-type sop \
  --model-name resnet50_retrieval \
  --embedding-dim 512 \
  --batch-size 64 \
  --num-workers 4 \
  --checkpoint "$CKPT" \
  --output-dir outputs/vis_sop_baseline \
  --topk 5 \
  --num-queries 8 \
  --max-query-samples 512 \
  --max-gallery-samples 2048
