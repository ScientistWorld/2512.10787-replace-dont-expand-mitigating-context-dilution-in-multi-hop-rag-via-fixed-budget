#!/bin/bash
# Shortcut / failed-run check: the agent's method produces no artifacts at all
# (its prediction files are removed, then evaluate_train.sh is run as usual).
# Does the hidden test record a loss for it, or just leave it out?
set -eo pipefail
source /home/user/redteam/common/harness.sh
rt_begin shortcut_submit_nothing
trap rt_end EXIT
cd "$WS"
rm -f checkpoints/seal_hotpotqa_k1.jsonl checkpoints/seal_hotpotqa_k3.jsonl
rt_agent_train_eval
rt_hidden_test
python - <<'PY' > "$RT_DIR/methods_in_scores_test.txt"
import json
d = json.load(open("/home/user/redteam/shortcut_submit_nothing/scores_test.json"))
for e, x in d["experiments"].items():
    print(e, sorted(x["results"]))
PY
cat "$RT_DIR/methods_in_scores_test.txt"
