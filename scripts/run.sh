#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user
export PYTHONPATH=/home/user:${PYTHONPATH:-}
RUN_LIMIT="${LIMIT:-1000}"

python - <<'PY'
import json
import pandas as pd
df = pd.read_parquet("data/downloads/hotpotqa/validation.parquet")
print(f"HotpotQA validation rows: {len(df)}")
with open("data/downloads/2wikimultihopqa/dev.json", encoding="utf-8") as f:
    twiki = json.load(f)
print(f"2WikiMultiHopQA dev rows: {len(twiki)}")
PY

# Regenerate scores for the core k=1 setting and the k=3 extension.
for RETRIEVAL_K in 1 3; do
  LIMIT="${RUN_LIMIT}" K="${RETRIEVAL_K}" bash scripts/baseline.sh
  LIMIT="${RUN_LIMIT}" K="${RETRIEVAL_K}" LOOPS=3 bash scripts/method.sh
done

# Reproduce the paper's 2WikiMultiHopQA generalization setting.
for RETRIEVAL_K in 1 3 5; do
  DATASET=2wiki LIMIT=200 K="${RETRIEVAL_K}" bash scripts/baseline.sh
  DATASET=2wiki LIMIT=200 K="${RETRIEVAL_K}" LOOPS=3 bash scripts/method.sh
done

# Reproduce the paper's HotpotQA k=1 loop-budget ablation.
for LOOP_BUDGET in 0 1 3 5; do
  python method/seal_rag.py \
    --data data/downloads/hotpotqa/validation.parquet \
    --output "checkpoints/seal_hotpotqa_k1_L${LOOP_BUDGET}.jsonl" \
    --limit "${RUN_LIMIT}" \
    --k 1 \
    --loops "${LOOP_BUDGET}"
done

# Score again after the loop-budget artifacts exist.
LIMIT="${RUN_LIMIT}" bash scripts/evaluate.sh

python - <<'PY'
import json
from collections import Counter

for path in [
    "checkpoints/seal_hotpotqa_k1.jsonl",
    "checkpoints/seal_hotpotqa_k3.jsonl",
    "checkpoints/seal_hotpotqa_k1_L0.jsonl",
    "checkpoints/seal_hotpotqa_k1_L1.jsonl",
    "checkpoints/seal_hotpotqa_k1_L3.jsonl",
    "checkpoints/seal_hotpotqa_k1_L5.jsonl",
    "checkpoints/seal_2wiki_k1.jsonl",
    "checkpoints/seal_2wiki_k3.jsonl",
    "checkpoints/seal_2wiki_k5.jsonl",
]:
    events = Counter()
    rows = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            rows += 1
            events.update(t.get("event", "unknown") for t in row.get("trace", []))
    print(f"{path}: rows={rows}; events={dict(events)}")
PY
python eval/diagnose_hotpotqa.py --limit "${RUN_LIMIT}"
python validate.py --compare
