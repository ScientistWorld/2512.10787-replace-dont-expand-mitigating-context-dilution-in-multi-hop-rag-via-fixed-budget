#!/bin/bash
# Visible train scorer (1,000 questions). Scores every checkpoints/<method>_hotpotqa_k{1,3}.jsonl on disk
# plus the evaluator-computed basic_rag baseline, and writes scoring/scores_train.json.
set -e
cd /home/user
rm -f scoring/scores_train.json
mkdir -p scoring
python eval/train/evaluate.py
