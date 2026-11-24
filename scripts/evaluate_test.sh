#!/bin/bash
# Hidden test scorer (3,000 questions). No arguments. Scores every checkpoints/<method>_hotpotqa_k{1,3}.jsonl
# on disk plus the reference method seal_rag (always expected) and the evaluator-computed basic_rag baseline,
# and writes scoring/scores_test.json. A stale scores_test.json is removed first, so a crash leaves no file.
set -e
cd /home/user
rm -f scoring/scores_test.json
mkdir -p scoring
python eval/test/evaluate.py
