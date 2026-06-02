#!/bin/bash
# Compute-node entrypoint for final verifier checks.

set -e

cd /home/user
export PYTHONPATH=/home/user:${PYTHONPATH:-}

bash scripts/evaluate.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
python validate.py --compare
