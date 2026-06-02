#!/bin/bash
# Run a baseline method from the paper.
#
# Baselines are simple reference methods the paper compares against. 
# Implement this only if applicable, i.e. the paper has baselines.
# You do not need to implement all baselines to begin — 
# just enough to validate that the evaluation pipeline works 
# and provide a reference point. You can decide to expand more baselines later.
# Each baseline must be actually run and scored through evaluate.sh
# so the numbers are verified, not self-reported.
# You can decide what this baseline script should do yourself.
#
# Usage:
#   bash scripts/baseline.sh <name>

set -e

cd /home/user
export PYTHONPATH=/home/user:${PYTHONPATH:-}

DATASET="${DATASET:-hotpotqa}"
if [ "${DATASET}" = "2wiki" ]; then
  DEFAULT_DATA="data/downloads/2wikimultihopqa/dev.json"
  DEFAULT_OUTPUT="checkpoints/basic_2wiki_k${K:-1}.jsonl"
else
  DEFAULT_DATA="data/downloads/hotpotqa/validation.parquet"
  DEFAULT_OUTPUT="checkpoints/basic_hotpotqa_k${K:-1}.jsonl"
fi

python baseline/basic_rag.py \
  --dataset "${DATASET}" \
  --data "${DATA_PATH:-${DEFAULT_DATA}}" \
  --output "${OUTPUT_PATH:-${DEFAULT_OUTPUT}}" \
  --limit "${LIMIT:-1000}" \
  --k "${K:-1}"
