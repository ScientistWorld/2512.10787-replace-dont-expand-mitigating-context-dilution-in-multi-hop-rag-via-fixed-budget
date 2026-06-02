#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user
export PYTHONPATH=/home/user:${PYTHONPATH:-}

python method/seal_rag.py \
  --data data/downloads/hotpotqa/validation.parquet \
  --output "checkpoints/seal_hotpotqa_k${K:-1}.jsonl" \
  --limit "${LIMIT:-1000}" \
  --k "${K:-1}" \
  --loops "${LOOPS:-3}"

bash scripts/evaluate.sh
