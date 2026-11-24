#!/bin/bash
# Run the paper's method (SEAL-RAG controller) on every train and test question at k=1 and k=3.
# Writes checkpoints/seal_rag_hotpotqa_k1.jsonl and checkpoints/seal_rag_hotpotqa_k3.jsonl.
# Usage: bash scripts/method.sh   (env: LOOPS=5 POOL=20 EPSILON=0.25 WORKERS=<n>)
set -e
cd /home/user
export PYTHONPATH=/home/user:${PYTHONPATH:-}
export PYTHONHASHSEED=0
bash scripts/prepare.sh
python method/seal_rag.py --k 1 3 --loops "${LOOPS:-5}" --pool "${POOL:-20}" --epsilon "${EPSILON:-0.25}" \
  ${WORKERS:+--workers "$WORKERS"}
