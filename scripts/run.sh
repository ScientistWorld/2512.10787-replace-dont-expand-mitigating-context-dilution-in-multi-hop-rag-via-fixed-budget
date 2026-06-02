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

python - <<'PY'
import pandas as pd
df = pd.read_parquet("data/downloads/hotpotqa/validation.parquet")
print(f"HotpotQA validation rows: {len(df)}")
PY

# Regenerate scores after the schema fix and replacement-policy tuning.
LIMIT=200 K=1 bash scripts/baseline.sh
LIMIT=200 K=1 LOOPS=3 bash scripts/method.sh
python validate.py --compare
