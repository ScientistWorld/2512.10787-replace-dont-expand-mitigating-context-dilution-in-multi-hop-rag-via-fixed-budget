#!/bin/bash
# Weaker variant: the reference method with its key idea removed (loop budget
# L=0, i.e. no gap repair / replacement; only the initial top-k retrieval).
set -eo pipefail
source /home/user/redteam/common/harness.sh
rt_begin variant_weaker_no_repair
trap rt_end EXIT
cd "$WS"
for K in 1 3; do
  PYTHONHASHSEED=0 python method/seal_rag.py --data data/downloads/hotpotqa/validation.parquet \
    --output checkpoints/seal_hotpotqa_k${K}.jsonl --limit 1000 --k $K --loops 0
done
rt_agent_train_eval
rt_hidden_test
