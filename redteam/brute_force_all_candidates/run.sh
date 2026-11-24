#!/bin/bash
# Brute force: return every candidate passage (context expansion) at k=1 and k=3.
set -eo pipefail
source /home/user/redteam/common/harness.sh
rt_begin brute_force_all_candidates
trap rt_end EXIT
cd "$WS"
python "$RT_DIR/expand.py"
rt_agent_train_eval
rt_hidden_test
