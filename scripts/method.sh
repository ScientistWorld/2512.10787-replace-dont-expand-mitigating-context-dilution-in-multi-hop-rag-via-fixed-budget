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

DATASET="${DATASET:-hotpotqa}"
if [ "${DATASET}" = "2wiki" ]; then
  DEFAULT_DATA="data/downloads/2wikimultihopqa/dev.json"
  DEFAULT_OUTPUT="checkpoints/seal_2wiki_k${K:-1}.jsonl"
else
  DEFAULT_DATA="data/downloads/hotpotqa/validation.parquet"
  DEFAULT_OUTPUT="checkpoints/seal_hotpotqa_k${K:-1}.jsonl"
fi

python method/seal_rag.py \
  --dataset "${DATASET}" \
  --data "${DATA_PATH:-${DEFAULT_DATA}}" \
  --output "${OUTPUT_PATH:-${DEFAULT_OUTPUT}}" \
  --limit "${LIMIT:-1000}" \
  --k "${K:-1}" \
  --loops "${LOOPS:-3}"

bash scripts/evaluate.sh
