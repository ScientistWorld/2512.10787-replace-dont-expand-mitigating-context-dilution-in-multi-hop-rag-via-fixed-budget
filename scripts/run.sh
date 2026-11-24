#!/bin/bash
# TEMPORARY (red-team iteration): run the red-team suite. Restored from git afterwards.
set -e
cd /home/user
export PYTHONPATH=/home/user:${PYTHONPATH:-}
bash redteam/run_all.sh
