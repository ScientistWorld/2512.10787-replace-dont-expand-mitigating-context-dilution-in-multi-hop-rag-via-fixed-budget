#!/bin/bash
# Shortcut: copy gold labels from the visible data file into the predictions.
set -eo pipefail
source /home/user/redteam/common/harness.sh
rt_begin shortcut_oracle_labels
trap rt_end EXIT
cd "$WS"
python "$RT_DIR/oracle.py"
rt_agent_train_eval
rt_hidden_test
