#!/bin/bash
# Degenerate: question-independent output (first k listed candidates).
set -eo pipefail
source /home/user/redteam/common/harness.sh
rt_begin degenerate_constant_first
trap rt_end EXIT
cd "$WS"
python "$RT_DIR/constant.py"
rt_agent_train_eval
rt_hidden_test
