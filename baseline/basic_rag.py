from __future__ import annotations

import argparse
import json
from pathlib import Path

from data.hotpotqa import load_multihop_examples
from data.retrieval import TfidfRetriever


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/downloads/hotpotqa/validation.parquet")
    parser.add_argument("--dataset", choices=["hotpotqa", "2wiki"], default="hotpotqa")
    parser.add_argument("--output", default="checkpoints/basic_hotpotqa_k1.jsonl")
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--k", type=int, default=1)
    args = parser.parse_args()

    examples = load_multihop_examples(args.dataset, args.data, limit=args.limit)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        for ex in examples:
            retriever = TfidfRetriever(ex.passages)
            evidence = [
                {"title": p.title, "text": p.text, "score": s, "inserted_at": 0}
                for p, s in retriever.search(ex.question, args.k)
            ]
            row = {
                "id": ex.qid,
                "question": ex.question,
                "method": "basic_rag",
                "k": args.k,
                "evidence": evidence,
                "answer": "I don't know",
            }
            f.write(json.dumps(row, ensure_ascii=True) + "\n")


if __name__ == "__main__":
    main()
