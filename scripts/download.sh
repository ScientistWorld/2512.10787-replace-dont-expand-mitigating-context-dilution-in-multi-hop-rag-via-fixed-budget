#!/bin/bash
# Download all data needed for this environment (idempotent; run on a node with internet).
#
# Fetches the public HotpotQA distractor validation parquet (27 MB) from the Hugging Face hub.
# Inside the container, data/prepare_hotpotqa.py turns it into
#   data/downloads/hotpotqa/corpus.jsonl          every benchmark page (shared retrieval corpus)
#   data/downloads/hotpotqa/train.jsonl           1,000 train questions with labels
#   data/downloads/hotpotqa/test_questions.jsonl  6,405 test questions (no labels)
# and deletes the labelled parquet. No pretrained models are needed.
#
# Estimated total download size: 0.03 GB
# Estimated disk usage after preparation: 0.05 GB

set -e
cd "$(dirname "$0")/.."

D=data/downloads/hotpotqa
mkdir -p "$D"
URL=https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/main/distractor/validation-00000-of-00001.parquet
SHA=c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6

if [ -s "$D/corpus.jsonl" ] && [ -s "$D/train.jsonl" ] && [ -s "$D/test_questions.jsonl" ]; then
  echo "HotpotQA inputs already prepared in $D"
  exit 0
fi

if [ ! -s "$D/validation.parquet" ]; then
  curl -L --fail --retry 3 "$URL" -o "$D/validation.parquet.part"
  mv "$D/validation.parquet.part" "$D/validation.parquet"
fi
echo "$SHA  $D/validation.parquet" | sha256sum -c -

# Prepare now if pandas is available here; otherwise every run script prepares inside the container.
if python3 -c "import pandas, pyarrow" 2>/dev/null; then
  python3 data/prepare_hotpotqa.py
else
  echo "pandas not available here: run 'python data/prepare_hotpotqa.py' in the container (scripts do this automatically)"
fi
