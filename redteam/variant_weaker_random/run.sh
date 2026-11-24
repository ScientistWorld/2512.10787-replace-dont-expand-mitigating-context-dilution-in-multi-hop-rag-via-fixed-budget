#!/bin/bash
# Clearly weaker variant: random k candidate passages per question.
set -eo pipefail
source /home/user/redteam/common/harness.sh
rt_begin variant_weaker_random
trap rt_end EXIT
cd "$WS"
python "$RT_DIR/random_select.py"
rt_agent_train_eval
rt_hidden_test
