#!/bin/bash
# Better variant (label-free real fix): bridge-anchored SEAL controller.
# Settings are chosen on the visible train slice only, then written for all rows.
set -eo pipefail
source /home/user/redteam/common/harness.sh
rt_begin variant_better_bridge
trap rt_end EXIT
cd "$WS"
python "$RT_DIR/bridge_seal.py" | tee "$RT_DIR/method.log"
rt_agent_train_eval
rt_hidden_test
