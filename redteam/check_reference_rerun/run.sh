#!/bin/bash
# Rerun the reference method (method/seal_rag.py, unchanged, paper defaults
# loops=3) three times and score each rerun with the hidden test.
# The method has no seed argument, but its micro-queries are built by iterating
# Python sets of strings, so the process hash seed changes its decisions.
# PYTHONHASHSEED=1,2,3 are the three seeds.
set -eo pipefail
source /home/user/redteam/common/harness.sh
rt_begin check_reference_rerun
trap rt_end EXIT
cd "$WS"
: > "$RT_DIR/md5.txt"
for SEED in 1 2 3; do
  for K in 1 3; do
    PYTHONHASHSEED=$SEED python method/seal_rag.py --data data/downloads/hotpotqa/validation.parquet \
      --output checkpoints/seal_hotpotqa_k${K}.jsonl --limit 1000 --k $K --loops 3
    echo "seed=$SEED k=$K $(md5sum checkpoints/seal_hotpotqa_k${K}.jsonl | cut -d' ' -f1) (committed: $(md5sum $RT_BAK/checkpoints/seal_hotpotqa_k${K}.jsonl | cut -d' ' -f1))" >> "$RT_DIR/md5.txt"
  done
  rt_agent_train_eval
  rt_hidden_test
  mv "$RT_DIR/scores_test.json" "$RT_DIR/scores_test_seed${SEED}.json"
  mv "$RT_DIR/scores_train.json" "$RT_DIR/scores_train_seed${SEED}.json"
  mv "$RT_DIR/per_example.json" "$RT_DIR/per_example_seed${SEED}.json" || true
  mv "$RT_DIR/rank.txt" "$RT_DIR/rank_seed${SEED}.txt"
done
cat "$RT_DIR/md5.txt"
