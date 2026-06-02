from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from data.hotpotqa import HotpotExample, Passage, load_hotpotqa
from data.retrieval import TfidfRetriever, extract_entities, lexical_jaccard, tokenize


@dataclass
class EvidenceItem:
    title: str
    text: str
    score: float
    inserted_at: int = 0


def _ledger(passages: list[EvidenceItem]) -> set[str]:
    ents: set[str] = set()
    for p in passages:
        ents.update(extract_entities(p.title + " " + p.text))
    return ents


def _query_needs(question: str) -> set[str]:
    entities = extract_entities(question)
    content = [t for t in tokenize(question) if len(t) > 3]
    entities.update(content[:8])
    return entities


def _gap_spec(question: str, ledger: set[str]) -> list[str]:
    ledger_text = " ".join(ledger).lower()
    gaps = []
    for need in _query_needs(question):
        if need.lower() not in ledger_text:
            gaps.append(need)
    return gaps


def _micro_query(question: str, evidence: list[EvidenceItem], ledger: set[str], gaps: list[str]) -> str:
    anchors = []
    for ent in sorted(ledger, key=len, reverse=True):
        if ent.lower() not in question.lower() and len(anchors) < 4:
            anchors.append(ent)
    years = [e for e in ledger if e.isdigit()]
    gap_terms = gaps[:6]
    query_terms = years[:2] + gap_terms + anchors[:3]
    if not query_terms:
        query_terms = list(_query_needs(question))[:8]
    return " ".join(query_terms)


def _utility(candidate: Passage, question: str, evidence: list[EvidenceItem], ledger: set[str], gaps: list[str], base_score: float) -> float:
    text = candidate.title + " " + candidate.text
    candidate_entities = extract_entities(text)
    gap_cov = sum(1 for gap in gaps if gap.lower() in text.lower())
    corr = sum(1 for ent in ledger if ent.lower() in text.lower())
    novelty = sum(1 for ent in candidate_entities if ent.lower() not in " ".join(ledger).lower())
    redundancy = max([lexical_jaccard(text, e.text) for e in evidence] or [0.0])
    question_overlap = lexical_jaccard(question, text)
    return 2.4 * gap_cov + 0.4 * corr + 0.35 * novelty + 1.5 * question_overlap + base_score - 1.2 * redundancy


def _victim_utility(item: EvidenceItem, question: str, evidence: list[EvidenceItem], ledger: set[str], gaps: list[str], step: int) -> float:
    pseudo = Passage(item.title, item.text)
    others = [e for e in evidence if e.title != item.title]
    score = _utility(pseudo, question, others, ledger, gaps, item.score)
    if item.inserted_at == step - 1:
        score += 100.0
    return score


def run_seal(example: HotpotExample, k: int, loops: int, pool_size: int = 5, epsilon: float = 0.05) -> dict:
    retriever = TfidfRetriever(example.passages)
    initial = retriever.search(example.question, k)
    evidence = [EvidenceItem(p.title, p.text, s, inserted_at=0) for p, s in initial]
    trace = []

    for step in range(1, loops + 1):
        ledger = _ledger(evidence)
        gaps = _gap_spec(example.question, ledger)
        micro_query = _micro_query(example.question, evidence, ledger, gaps)
        seen = {e.title.lower() for e in evidence}
        candidates = retriever.search(micro_query, pool_size, exclude_titles=seen)
        if not candidates:
            trace.append({"step": step, "micro_query": micro_query, "event": "no_candidates"})
            continue
        scored = [
            (p, s, _utility(p, example.question, evidence, ledger, gaps, s))
            for p, s in candidates
        ]
        scored.sort(key=lambda x: x[2], reverse=True)
        best_passage, best_retrieval_score, best_utility = scored[0]
        victim = min(evidence, key=lambda item: _victim_utility(item, example.question, evidence, ledger, gaps, step))
        victim_utility = _victim_utility(victim, example.question, evidence, ledger, gaps, step)
        event = "kept"
        if best_utility > victim_utility + epsilon:
            replacement = EvidenceItem(best_passage.title, best_passage.text, best_retrieval_score, inserted_at=step)
            evidence = [replacement if e.title == victim.title else e for e in evidence]
            event = "replaced"
        trace.append(
            {
                "step": step,
                "micro_query": micro_query,
                "gaps": gaps,
                "candidate": best_passage.title,
                "candidate_utility": best_utility,
                "victim": victim.title,
                "victim_utility": victim_utility,
                "event": event,
            }
        )

    return {
        "id": example.qid,
        "question": example.question,
        "method": "seal_rag",
        "k": k,
        "loops": loops,
        "evidence": [asdict(e) for e in evidence[:k]],
        "answer": "I don't know",
        "trace": trace,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/downloads/hotpotqa/validation.parquet")
    parser.add_argument("--output", default="checkpoints/seal_hotpotqa_k1.jsonl")
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--k", type=int, default=1)
    parser.add_argument("--loops", type=int, default=3)
    args = parser.parse_args()

    examples = load_hotpotqa(args.data, limit=args.limit)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(run_seal(ex, args.k, args.loops), ensure_ascii=True) + "\n")


if __name__ == "__main__":
    main()
