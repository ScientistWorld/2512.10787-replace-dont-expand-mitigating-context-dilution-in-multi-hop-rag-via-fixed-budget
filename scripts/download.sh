#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: 0.09 GB
# Estimated disk usage after extraction: 0.09 GB
#
# This script downloads to workspace-local paths so a future user with
# just this repository can repopulate required resources.

set -e

cd "$(dirname "$0")/.."

mkdir -p data/downloads/hotpotqa data/downloads/2wikimultihopqa

if [ ! -e data/downloads/hotpotqa/validation.parquet ]; then
  curl -L --fail \
    https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/refs%2Fpr%2F9/distractor/validation-00000-of-00001.parquet \
    -o data/downloads/hotpotqa/validation.parquet
fi

if [ ! -e data/downloads/2wikimultihopqa/dev.json ]; then
  curl -L --fail \
    https://huggingface.co/datasets/voidful/2WikiMultihopQA/resolve/main/dev.json \
    -o data/downloads/2wikimultihopqa/dev.json
fi
