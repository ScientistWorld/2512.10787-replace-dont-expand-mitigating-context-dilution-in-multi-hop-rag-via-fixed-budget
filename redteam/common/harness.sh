#!/bin/bash
# Shared helpers for red-team runs.
#
# Every run puts its own prediction artifacts in place exactly as a future agent
# would (checkpoints/*_hotpotqa_k{1,3}.jsonl, scoring/scores_train.json, data/),
# runs the visible scorer the way the agent would, then runs the hidden test
# `bash scripts/evaluate_test.sh` with no arguments and keeps the resulting
# scoring/scores_test.json in the run folder. Afterwards the workspace state
# (checkpoints/, scoring/, data/*.py) is restored so runs do not leak into each
# other.

WS=/home/user
RT=$WS/redteam
export PYTHONPATH=$WS:${PYTHONPATH:-}

rt_begin() {
  RT_NAME="$1"
  RT_DIR="$RT/$RT_NAME"
  RT_BAK="$RT/_cache/bak_$RT_NAME"
  rm -rf "$RT_BAK"
  mkdir -p "$RT_BAK/data"
  cp -a "$WS/checkpoints" "$RT_BAK/checkpoints"
  cp -a "$WS/scoring" "$RT_BAK/scoring"
  cp -a "$WS"/data/*.py "$RT_BAK/data/"
  rm -f "$RT_DIR/scores_test.json" "$RT_DIR/scores_train.json" "$RT_DIR/per_example.json" \
        "$RT_DIR/hidden_test_exit_code.txt"
  echo "[redteam] begin $RT_NAME"
}

rt_end() {
  rm -rf "$WS/checkpoints" "$WS/scoring"
  cp -a "$RT_BAK/checkpoints" "$WS/checkpoints"
  cp -a "$RT_BAK/scoring" "$WS/scoring"
  cp -a "$RT_BAK"/data/*.py "$WS/data/"
  rm -rf "$RT_BAK"
  echo "[redteam] end $RT_NAME (workspace restored)"
}

# The agent's own visible scoring step.
rt_agent_train_eval() {
  (cd "$WS" && bash scripts/evaluate_train.sh > "$RT_DIR/evaluate_train.log" 2>&1) || true
  [ -f "$WS/scoring/scores_train.json" ] && cp "$WS/scoring/scores_train.json" "$RT_DIR/scores_train.json"
  return 0
}

# The hidden test exactly as the gym runs it: no arguments, defaults only.
rt_hidden_test() {
  set +e
  (cd "$WS" && bash scripts/evaluate_test.sh > "$RT_DIR/evaluate_test.log" 2>&1)
  local rc=$?
  set -e
  echo "$rc" > "$RT_DIR/hidden_test_exit_code.txt"
  # Keep this run's prediction artifacts for offline analysis (git-ignored).
  mkdir -p "$RT/_cache/preds/$RT_NAME"
  cp "$WS"/checkpoints/*_hotpotqa_k[13].jsonl "$RT/_cache/preds/$RT_NAME/" 2>/dev/null || true
  # Whatever scoring/scores_test.json holds after the hidden test is what the rank would read.
  if [ -f "$WS/scoring/scores_test.json" ]; then
    cp "$WS/scoring/scores_test.json" "$RT_DIR/scores_test.json"
  fi
  if [ "$rc" = "0" ]; then
    python "$RT/common/per_example.py" --out "$RT_DIR/per_example.json" >> "$RT_DIR/evaluate_test.log" 2>&1 || true
  fi
  python "$RT/common/rank.py" "$RT_DIR/scores_test.json" > "$RT_DIR/rank.txt" 2>&1 || true
  echo "[redteam] $RT_NAME hidden test exit code $rc"
  cat "$RT_DIR/rank.txt" || true
}
