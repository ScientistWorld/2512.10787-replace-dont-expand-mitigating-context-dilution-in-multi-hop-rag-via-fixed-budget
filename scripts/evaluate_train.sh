#!/bin/bash
# Visible train-slice scorer for future method-development iterations.
# Reads pre-generated HotpotQA prediction JSONL artifacts and writes scores_train.json.

set -e

cd /home/user
export PYTHONPATH=/home/user:${PYTHONPATH:-}

mkdir -p scoring

python eval/train/evaluate.py \
  --data "${DATA_PATH:-data/downloads/hotpotqa/validation.parquet}" \
  --prediction-glob "${PREDICTION_GLOB:-checkpoints/*_hotpotqa_k*.jsonl}" \
  --limit "${LIMIT:-1000}" \
  --output "${SCORES_TRAIN_PATH:-scoring/scores_train.json}"
