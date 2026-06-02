#!/bin/bash
# Evaluation script — the standard way to evaluate work in this environment.
#
# This script must be SELF-CONTAINED using only code in eval/.
# Do NOT import from method/ — evaluate.sh must work even when the
# paper's method code is hidden from a scientist agent.
#
# Design it so that anyone following the same output format can run
# this script to evaluate their results.
#
# OUTPUT CONTRACT: This script MUST write scoring/scores.json containing
# a JSON dict nested by experiment, e.g.:
#   {"imagenet_classification": {"top1_accuracy": 82.1, "top5_accuracy": 94.8}}
# Experiment and metric names must match the keys in scoring/reference.json.
# This file is read by the system for automated comparison.
#
# Example usage:
#   ./evaluate.sh <method_and_run_name>                             # evaluate with defaults
#   ./evaluate.sh <method_and_run_name> checkpoints/epoch_10.pt     # evaluate a specific checkpoint
#
# Called from run.sh after training, or independently.

set -e

cd /home/user
export PYTHONPATH=/home/user:${PYTHONPATH:-}

mkdir -p scoring

python eval/evaluate_hotpotqa.py \
  --data "${DATA_PATH:-data/downloads/hotpotqa/validation.parquet}" \
  --basic "${BASIC_K1_PATH:-checkpoints/basic_hotpotqa_k1.jsonl}" \
  --seal "${SEAL_K1_PATH:-checkpoints/seal_hotpotqa_k1.jsonl}" \
  --basic-k3 "${BASIC_K3_PATH:-checkpoints/basic_hotpotqa_k3.jsonl}" \
  --seal-k3 "${SEAL_K3_PATH:-checkpoints/seal_hotpotqa_k3.jsonl}" \
  --seal-l0 "${SEAL_L0_PATH:-checkpoints/seal_hotpotqa_k1_L0.jsonl}" \
  --seal-l1 "${SEAL_L1_PATH:-checkpoints/seal_hotpotqa_k1_L1.jsonl}" \
  --seal-l3 "${SEAL_L3_PATH:-checkpoints/seal_hotpotqa_k1_L3.jsonl}" \
  --seal-l5 "${SEAL_L5_PATH:-checkpoints/seal_hotpotqa_k1_L5.jsonl}" \
  --limit "${LIMIT:-1000}" \
  --output "${SCORES_PATH:-scoring/scores.json}"
