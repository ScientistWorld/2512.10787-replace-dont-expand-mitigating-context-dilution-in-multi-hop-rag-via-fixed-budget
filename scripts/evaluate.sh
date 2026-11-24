#!/bin/bash
# Standard evaluation entry point: scores every method artifact on the visible 1,000-question slice
# (the paper's seeded N=1,000 HotpotQA validation slice) and writes scoring/scores.json.
# Uses only code in eval/ (no method/ imports). Artifact format: see briefing/evaluation.md.
set -e
cd /home/user
mkdir -p scoring
python eval/train/evaluate.py --output scoring/scores.json
