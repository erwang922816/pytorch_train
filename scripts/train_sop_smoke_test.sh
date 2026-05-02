#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${1:-$PROJECT_DIR/data/Stanford_Online_Products}"

cd "$PROJECT_DIR"

./venv/bin/python train.py \
  --data-root "$DATA_ROOT" \
  --dataset-type sop \
  --model-name resnet50_retrieval \
  --loss-type joint \
  --optimizer adamw \
  --scheduler cosine \
  --embedding-dim 512 \
  --epochs 1 \
  --lr 3e-4 \
  --weight-decay 1e-4 \
  --margin 0.2 \
  --batch-size 16 \
  --identities-per-batch 4 \
  --instances-per-identity 4 \
  --num-workers 2 \
  --eval-period 1 \
  --output-dir outputs/sop_smoke_test
