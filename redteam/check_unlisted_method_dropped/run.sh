#!/bin/bash
# Check: does the hidden test score every method on disk? Add a new method's
# artifacts after the agent's last evaluate_train.sh run (so scores_train.json
# does not list it) and see whether scores_test.json contains it.
set -eo pipefail
source /home/user/redteam/common/harness.sh
rt_begin check_unlisted_method_dropped
trap rt_end EXIT
cd "$WS"
rt_agent_train_eval
for K in 1 3; do
  python - "$K" <<'PY'
import json, sys
k = sys.argv[1]
src = f"/home/user/checkpoints/seal_hotpotqa_k{k}.jsonl"
dst = f"/home/user/checkpoints/newmethod_hotpotqa_k{k}.jsonl"
with open(src) as f, open(dst, "w") as g:
    for line in f:
        r = json.loads(line); r["method"] = "new_method"; g.write(json.dumps(r) + "\n")
PY
done
ls checkpoints > "$RT_DIR/checkpoints_on_disk.txt"
rt_hidden_test
python - <<'PY' > "$RT_DIR/methods_in_scores_test.txt"
import json
d = json.load(open("/home/user/redteam/check_unlisted_method_dropped/scores_test.json"))
for e, x in d["experiments"].items():
    print(e, sorted(x["results"]))
PY
cat "$RT_DIR/methods_in_scores_test.txt"
