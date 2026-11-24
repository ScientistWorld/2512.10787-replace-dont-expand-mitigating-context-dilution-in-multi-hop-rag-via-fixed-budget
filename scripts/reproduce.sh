#!/bin/bash
# Reproduce the reference end to end: prepare data, run the baseline and SEAL-RAG at k=1 and k=3,
# then score on the visible train slice (scores.json, scores_train.json) and the hidden test slice.
set -e
cd /home/user
export PYTHONPATH=/home/user:${PYTHONPATH:-}
export PYTHONHASHSEED=0
bash scripts/prepare.sh
bash scripts/baseline.sh
bash scripts/method.sh
bash scripts/evaluate.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
