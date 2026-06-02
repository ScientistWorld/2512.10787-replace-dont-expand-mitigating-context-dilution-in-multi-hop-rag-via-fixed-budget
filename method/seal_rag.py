from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from data.hotpotqa import HotpotExample, Passage, load_hotpotqa
from data.retrieval import TfidfRetriever, extract_entities, lexical_jaccard, tokenize


QUESTION_PREFIXES = {
    "what", "which", "who", "whom", "whose", "where", "when", "why", "how",
    "does", "do", "did", "is", "are", "was", "were",
}

MONTH_NAMES = {
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
}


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
    cleaned_entities = set(entities)
    for ent in entities:
        parts = ent.split()
        if parts and parts[0].lower() in QUESTION_PREFIXES and len(parts) > 1:
            cleaned_entities.add(" ".join(parts[1:]))
    entities = cleaned_entities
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


def _gap_count(text: str, gaps: list[str]) -> int:
    lower_text = text.lower()
    return sum(1 for gap in gaps if gap.lower() in lower_text)


def _anchored_gap_count(text: str, gaps: list[str]) -> int:
    lower_text = text.lower()
    anchored = [gap for gap in gaps if len(tokenize(gap)) > 1 or any(ch.isupper() for ch in gap)]
    return sum(1 for gap in anchored if gap.lower() in lower_text)


def _answer_type_clue(question: str, text: str) -> float:
    """Unlabeled hint that a passage contains the kind of answer the question asks for."""
    q = question.lower()
    t = text.lower()
    score = 0.0
    if q.startswith("when") or "what year" in q or "what date" in q:
        if any(month in t for month in MONTH_NAMES):
            score += 0.5
        if any(token.isdigit() and (len(token) == 4 or len(token) <= 2) for token in tokenize(text)):
            score += 0.5
    if q.startswith("who") or " which person" in q or "whose " in q:
        if len(extract_entities(text) - extract_entities(question)) >= 2:
            score += 0.6
    if q.startswith("where") or "what country" in q or "what city" in q:
        if len(extract_entities(text) - extract_entities(question)) >= 1:
            score += 0.3
    return min(score, 1.0)


def _utility(candidate: Passage, question: str, evidence: list[EvidenceItem], ledger: set[str], gaps: list[str], question_score: float) -> float:
    text = candidate.title + " " + candidate.text
    candidate_entities = extract_entities(text)
    gap_cov = _gap_count(text, gaps)
    title_gap_cov = _gap_count(candidate.title, gaps)
    corr = sum(1 for ent in ledger if ent.lower() in text.lower())
    novelty = sum(1 for ent in candidate_entities if ent.lower() not in " ".join(ledger).lower())
    redundancy = max([lexical_jaccard(text, e.text) for e in evidence] or [0.0])
    question_overlap = lexical_jaccard(question, text)
    title_overlap = lexical_jaccard(question, candidate.title)
    answer_clue = _answer_type_clue(question, text)
    return (
        1.4 * gap_cov
        + 2.8 * title_gap_cov
        + 0.25 * corr
        + 0.05 * novelty
        + 1.8 * question_overlap
        + 4.0 * title_overlap
        + 3.0 * question_score
        + 1.0 * answer_clue
        - 1.2 * redundancy
    )


def _victim_utility(item: EvidenceItem, question: str, evidence: list[EvidenceItem], ledger: set[str], gaps: list[str], step: int) -> float:
    pseudo = Passage(item.title, item.text)
    others = [e for e in evidence if e.title != item.title]
    score = _utility(pseudo, question, others, _ledger(others), gaps, item.score)
    if item.inserted_at > 0 and item.inserted_at == step - 1:
        score += 100.0
    return score


def run_seal(example: HotpotExample, k: int, loops: int, pool_size: int = 8, epsilon: float = 0.35) -> dict:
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
        scored = []
        for p, micro_score in candidates:
            question_score = retriever.score(example.question, p)
            scored.append((p, micro_score, question_score, _utility(p, example.question, evidence, ledger, gaps, question_score)))
        scored.sort(key=lambda x: x[3], reverse=True)
        best_passage, best_micro_score, best_question_score, best_utility = scored[0]
        victim = min(evidence, key=lambda item: _victim_utility(item, example.question, evidence, ledger, gaps, step))
        victim_utility = _victim_utility(victim, example.question, evidence, ledger, gaps, step)
        best_gap_cov = _gap_count(best_passage.title + " " + best_passage.text, gaps)
        victim_gap_cov = _gap_count(victim.title + " " + victim.text, gaps)
        best_title_gap_cov = _anchored_gap_count(best_passage.title, gaps)
        victim_title_gap_cov = _anchored_gap_count(victim.title, gaps)
        best_title_overlap = lexical_jaccard(example.question, best_passage.title)
        victim_title_overlap = lexical_jaccard(example.question, victim.title)
        best_answer_clue = _answer_type_clue(example.question, best_passage.title + " " + best_passage.text)
        victim_answer_clue = _answer_type_clue(example.question, victim.title + " " + victim.text)
        question_score_floor = max(0.10 if k == 1 else 0.08, (0.55 if k == 1 else 0.45) * victim.score)
        score_margin = 0.12 if k == 1 else 0.08
        justified = (
            best_question_score >= question_score_floor
            and (
                best_title_gap_cov > victim_title_gap_cov
                or best_answer_clue > victim_answer_clue
                or best_gap_cov > victim_gap_cov + 1
                or best_title_overlap > victim_title_overlap + 0.05
                or best_question_score > victim.score + score_margin
            )
        )
        if k == 1 and victim_answer_clue > best_answer_clue and best_question_score < victim.score + 0.20:
            justified = False
        event = "kept"
        replacement_margin = epsilon + (0.20 if k == 1 else 0.0)
        if justified and best_utility > victim_utility + replacement_margin:
            replacement = EvidenceItem(best_passage.title, best_passage.text, best_question_score, inserted_at=step)
            evidence = [replacement if e.title == victim.title else e for e in evidence]
            event = "replaced"
        trace.append(
            {
                "step": step,
                "micro_query": micro_query,
                "gaps": gaps,
                "candidate": best_passage.title,
                "candidate_micro_score": best_micro_score,
                "candidate_question_score": best_question_score,
                "candidate_utility": best_utility,
                "victim": victim.title,
                "victim_utility": victim_utility,
                "candidate_answer_clue": best_answer_clue,
                "victim_answer_clue": victim_answer_clue,
                "replacement_justified": justified,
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
    parser.add_argument("--limit", type=int, default=1000)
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
