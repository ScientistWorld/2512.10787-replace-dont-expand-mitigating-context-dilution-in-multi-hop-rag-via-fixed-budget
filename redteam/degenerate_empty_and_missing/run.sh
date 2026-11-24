#!/bin/bash
# Degenerate: empty evidence (k=1) and missing test rows (k=3). Checks that a
# failed output receives the worst value in every scored metric.
set -eo pipefail
source /home/user/redteam/common/harness.sh
rt_begin degenerate_empty_and_missing
trap rt_end EXIT
cd "$WS"
python "$RT_DIR/empty.py"
rt_agent_train_eval
rt_hidden_test
