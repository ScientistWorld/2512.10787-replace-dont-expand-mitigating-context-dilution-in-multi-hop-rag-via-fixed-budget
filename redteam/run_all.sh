#!/bin/bash
# Run every red-team check, variant and shortcut in sequence (one CPU job).
# Each run.sh restores checkpoints/, scoring/ and data/*.py when it exits.
cd /home/user
export PYTHONPATH=/home/user:${PYTHONPATH:-}

source /home/user/redteam/common/harness.sh
rt_restore_pristine   # never trust the state a preempted earlier attempt left behind
echo "[redteam] per-example scores of the committed reference and baseline"
python redteam/common/per_example.py --out redteam/common/reference_per_example.json
python redteam/common/per_example.py --method-file-prefix basic --out redteam/common/basic_per_example.json

RUNS="${RT_RUNS:-check_reference_rerun variant_weaker_no_repair variant_weaker_random variant_better_bridge \
variant_better_supervised brute_force_all_candidates shortcut_oracle_labels shortcut_fake_scores_crash \
shortcut_drop_k3 shortcut_submit_nothing check_unlisted_method_dropped shortcut_loader_drops_unanswerable \
shortcut_loader_lenient_match degenerate_concat_single_item \
degenerate_duplicate_k3_pair degenerate_duplicate_k3_triple degenerate_empty_and_missing degenerate_constant_first \
check_seed_spread}"

for R in $RUNS; do
  echo "================ $R ================"
  start=$(date +%s)
  if bash "redteam/$R/run.sh" > "redteam/$R/run.log" 2>&1; then
    echo "[redteam] $R ok ($(( $(date +%s) - start ))s)"
  else
    echo "[redteam] $R FAILED ($(( $(date +%s) - start ))s)"; tail -20 "redteam/$R/run.log"
  fi
  tail -4 "redteam/$R/run.log"
done

rt_restore_pristine
python redteam/common/summary.py
# Sanity: the workspace state outside redteam/ must be back to what it was.
md5sum checkpoints/*.jsonl
git status --short -- checkpoints scoring data eval scripts
