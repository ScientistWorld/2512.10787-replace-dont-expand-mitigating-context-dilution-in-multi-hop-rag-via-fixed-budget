#!/bin/bash
# Hardening job (CPU). Reproduces the reference end to end from the final code and checks the hidden test:
#   0. verify the hidden test files against the public parquet, then prepare the gym inputs
#   1. baseline + SEAL-RAG (k=1,3) on all 4,000 questions; determinism rerun (1 worker, other hash seed)
#   2. variants (better / weaker / simple rule / loop budgets)          -> redteam/_cache/hardening/variants
#   3. variants and shortcuts through `bash scripts/evaluate_test.sh`   -> redteam/hardening/results
#   4. scores.json / scores_train.json / scores_test.json from the reference runs alone, then validate.py
set -e
cd /home/user
export PYTHONPATH=/home/user
export PYTHONHASHSEED=0
RES=redteam/hardening/results
mkdir -p "$RES" redteam/_cache/hardening
SECONDS=0
step() { echo "[run.sh ${SECONDS}s] $*"; }

step "0. data"
if [ -f data/downloads/hotpotqa/validation.parquet ]; then
  python eval/test/build_test_set.py --write | tee "$RES/build_test_set.log"
fi
same() { python -c "import sys; sys.exit(open(sys.argv[1],'rb').read() != open(sys.argv[2],'rb').read())" "$1" "$2"; }
same eval/test/corpus_hashes.txt eval/train/corpus_hashes.txt || cp eval/test/corpus_hashes.txt eval/train/corpus_hashes.txt
bash scripts/prepare.sh
(cd data/downloads/hotpotqa && sha256sum corpus.jsonl train.jsonl test_questions.jsonl) | tee "$RES/prepared_sha256.txt"
nproc | tee "$RES/nproc.txt"

VAR=redteam/_cache/hardening/variants
NQ=$(( $(wc -l < data/downloads/hotpotqa/train.jsonl) + $(wc -l < data/downloads/hotpotqa/test_questions.jsonl) ))
rows() { [ -s "$1" ] && wc -l < "$1" || echo 0; }
if [ "$(rows checkpoints/seal_rag_hotpotqa_k3.jsonl)" = "$NQ" ] && [ "$(rows checkpoints/basic_rag_hotpotqa_k3.jsonl)" = "$NQ" ] \
   && [ "$(rows "$VAR/seal_rag_learned_k3_hotpotqa_k3.jsonl")" = "$NQ" ] && [ "${FORCE_RERUN:-0}" != "1" ]; then
  step "1-2. reference and variant artifacts from the final method code already present (resume; FORCE_RERUN=1 regenerates)"
  ls -la checkpoints "$VAR"
else
step "1. reference runs"
rm -rf checkpoints && mkdir -p checkpoints
bash scripts/baseline.sh
bash scripts/method.sh
RR=redteam/_cache/hardening/rerun
rm -rf "$RR"
PYTHONHASHSEED=7 python method/seal_rag.py --workers 1 --out-dir "$RR"
for k in 1 3; do
  if same "$RR/seal_rag_hotpotqa_k$k.jsonl" "checkpoints/seal_rag_hotpotqa_k$k.jsonl"; then r=identical; else r=DIFFERENT; fi
  echo "seal_rag k=$k rerun (1 worker, PYTHONHASHSEED=7): $r" | tee -a "$RES/determinism.txt"
done

step "2. variants"
python redteam/hardening/variants.py --out "$VAR"
fi

step "3. scenarios through the hidden test"
# keep only the reference runs in checkpoints/ (a killed earlier attempt may have left variants there)
find checkpoints -maxdepth 1 -type f ! -name 'seal_rag_hotpotqa_k[13].jsonl' ! -name 'basic_rag_hotpotqa_k[13].jsonl' -delete
ls checkpoints
python redteam/hardening/scenarios.py > "$RES/scenarios.stdout" 2>&1 || { cat "$RES/scenarios.stdout"; exit 1; }

step "4. final reference scores"
ls checkpoints
bash scripts/evaluate.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
python validate.py --compare --post-design | tee "$RES/validate.log"
step "done"
