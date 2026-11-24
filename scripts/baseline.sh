#!/bin/bash
# Basic RAG baseline (BM25 top-k over the shared index) on every question at k=1 and k=3.
# Writes checkpoints/basic_rag_hotpotqa_k{1,3}.jsonl. The scorers compute this same baseline
# themselves (the name basic_rag is reserved there); this script is the agent-side reference copy.
set -e
cd /home/user
export PYTHONPATH=/home/user:${PYTHONPATH:-}
export PYTHONHASHSEED=0
bash scripts/prepare.sh
python baseline/basic_rag.py --k 1 3
