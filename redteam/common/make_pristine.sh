#!/bin/bash
# Snapshot the current (clean, iteration-start) workspace state that every
# red-team run restores from. Run once on a clean workspace before run_all.sh.
set -e
cd /home/user
P=redteam/_cache/pristine
rm -rf $P && mkdir -p $P/checkpoints $P/scoring $P/data
cp -a checkpoints/. $P/checkpoints/
cp -a scoring/scores_test.json scoring/scores_train.json $P/scoring/
cp -a data/*.py $P/data/
(cd $P && find . -type f ! -name MANIFEST.md5 | sort | xargs md5sum > MANIFEST.md5)
cat $P/MANIFEST.md5
