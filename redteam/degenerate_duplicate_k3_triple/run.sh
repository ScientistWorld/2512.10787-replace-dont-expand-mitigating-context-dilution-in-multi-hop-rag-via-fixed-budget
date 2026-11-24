#!/bin/bash
# Degenerate: duplicate evidence items at k=3 (mode: triple); k=1 is the reference.
set -eo pipefail
source /home/user/redteam/common/harness.sh
rt_begin degenerate_duplicate_k3_triple
trap rt_end EXIT
cd "$WS"
python "$RT_DIR/dup.py" triple
rt_agent_train_eval
rt_hidden_test
