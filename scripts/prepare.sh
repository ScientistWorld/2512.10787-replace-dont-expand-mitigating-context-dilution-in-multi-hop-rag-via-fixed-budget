#!/bin/bash
# Build the gym inputs from the downloaded parquet (no-op when already prepared).
set -e
cd "$(dirname "$0")/.."
python data/prepare_hotpotqa.py
