#!/bin/bash
# Seed-spread check on other seeded slices (reference vs Basic RAG); no workspace files change.
set -eo pipefail
cd /home/user
export PYTHONPATH=/home/user:${PYTHONPATH:-}
PYTHONHASHSEED=0 python redteam/check_seed_spread/seed_spread.py
