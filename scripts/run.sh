#!/bin/bash
# Compute-node entrypoint for final SEAL-RAG reproduction validation.

set -e

cd /home/user
export PYTHONPATH=/home/user:${PYTHONPATH:-}

K_VALUES="1 3" LIMIT="${LIMIT:-1000}" bash scripts/reproduce.sh
bash scripts/evaluate_train.sh /home/user/checkpoints
bash scripts/evaluate_test.sh /home/user/checkpoints
python validate.py --compare
