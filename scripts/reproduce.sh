#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction — 
# You do not need to run this, but keep this in good shape
# so other agents can easily run a full loop of reproduction and get the paper's numbers.

set -e

cd /home/user
export PYTHONPATH=/home/user:${PYTHONPATH:-}

for RETRIEVAL_K in ${K_VALUES:-1 3}; do
  LIMIT="${LIMIT:-1000}" K="${RETRIEVAL_K}" bash scripts/baseline.sh
  LIMIT="${LIMIT:-1000}" K="${RETRIEVAL_K}" LOOPS="${LOOPS:-3}" bash scripts/method.sh
done
