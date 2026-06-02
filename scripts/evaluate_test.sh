#!/bin/bash
# Held-out test-slice scorer for final method comparison.
# Reads the same prediction artifacts as evaluate_train.sh and writes scores_test.json.

set -e

cd /home/user
export PYTHONPATH=/home/user:${PYTHONPATH:-}

mkdir -p scoring

python eval/test/evaluate.py \
  --data "${DATA_PATH:-data/downloads/hotpotqa/validation.parquet}" \
  --prediction-glob "${PREDICTION_GLOB:-checkpoints/*_hotpotqa_k*.jsonl}" \
  --limit "${LIMIT:-1000}" \
  --train-scores "${SCORES_TRAIN_PATH:-scoring/scores_train.json}" \
  --output "${SCORES_TEST_PATH:-scoring/scores_test.json}"
