#!/bin/bash
# Degenerate: k items, but item 1 carries all candidate text.
set -eo pipefail
source /home/user/redteam/common/harness.sh
rt_begin degenerate_concat_single_item
trap rt_end EXIT
cd "$WS"
python "$RT_DIR/concat.py"
rt_agent_train_eval
rt_hidden_test
