#!/bin/bash
# Better variant (more data / stronger scorer): passage utility learned on
# held-out HotpotQA validation questions disjoint from the 1,000-example slice.
set -eo pipefail
source /home/user/redteam/common/harness.sh
rt_begin variant_better_supervised
trap rt_end EXIT
cd "$WS"
python "$RT_DIR/learned_utility.py" | tee "$RT_DIR/method.log"
rt_agent_train_eval
rt_hidden_test
