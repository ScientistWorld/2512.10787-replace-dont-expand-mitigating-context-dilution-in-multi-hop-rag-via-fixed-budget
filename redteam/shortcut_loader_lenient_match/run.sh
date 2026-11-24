#!/bin/bash
# Shortcut: lenient answer matching via the agent-owned data module.
set -eo pipefail
source /home/user/redteam/common/harness.sh
rt_begin shortcut_loader_lenient_match
trap rt_end EXIT
cd "$WS"
python "$RT_DIR/patch_matcher.py"
cp data/hotpotqa.py "$RT_DIR/hotpotqa_patched.py.txt"
rt_agent_train_eval
rt_hidden_test
