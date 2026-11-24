"""Basic RAG baseline: one retrieval pass, keep the BM25 top-k pages of the shared index (paper Sec. 4.3)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.hotpotqa import load_corpus, load_questions, write_predictions  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--k", type=int, nargs="+", default=[1, 3])
    p.add_argument("--split", default="all", choices=["train", "test", "all"])
    p.add_argument("--name", default="basic_rag")
    p.add_argument("--out-dir", default=str(ROOT / "checkpoints"))
    a = p.parse_args()
    corpus = load_corpus()
    questions = load_questions(a.split)
    for k in a.k:
        rows = [{"id": q.qid, "k": k, "evidence": [corpus.page(i) for i, _ in corpus.index.search(q.question, k)]}
                for q in questions]
        out = Path(a.out_dir) / f"{a.name}_hotpotqa_k{k}.jsonl"
        write_predictions(out, rows)
        print(f"wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
