from __future__ import annotations

import math
import re
from collections import Counter

from data.hotpotqa import Passage


STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "in", "to", "for", "on", "by", "with", "from",
    "that", "this", "which", "who", "what", "when", "where", "was", "were", "is", "are",
    "did", "does", "do", "same", "as", "than", "also", "its", "it", "his", "her",
}


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in re.findall(r"[A-Za-z0-9]+", text) if t.lower() not in STOPWORDS and len(t) > 1]


def extract_entities(text: str) -> set[str]:
    entities = set()
    for match in re.finditer(r"\b(?:[A-Z][A-Za-z0-9'&.-]+(?:\s+|$)){1,5}", text):
        ent = re.sub(r"\s+", " ", match.group(0)).strip(" ,.;:()")
        if len(ent) > 2 and ent.lower() not in STOPWORDS:
            entities.add(ent)
    for match in re.finditer(r"\b(?:1[5-9]\d{2}|20\d{2})\b", text):
        entities.add(match.group(0))
    return entities


class TfidfRetriever:
    def __init__(self, passages: list[Passage]):
        self.passages = passages
        self.doc_tokens = [tokenize(p.title + " " + p.text) for p in passages]
        df: Counter[str] = Counter()
        for toks in self.doc_tokens:
            df.update(set(toks))
        n = max(1, len(passages))
        self.idf = {tok: math.log((n + 1) / (freq + 1)) + 1.0 for tok, freq in df.items()}
        self.doc_vecs = [self._vector(toks) for toks in self.doc_tokens]
        self.doc_norms = [math.sqrt(sum(v * v for v in vec.values())) or 1.0 for vec in self.doc_vecs]

    def _vector(self, tokens: list[str]) -> dict[str, float]:
        counts = Counter(tokens)
        return {tok: count * self.idf.get(tok, 1.0) for tok, count in counts.items()}

    def score(self, query: str, passage: Passage) -> float:
        try:
            idx = self.passages.index(passage)
        except ValueError:
            return 0.0
        qvec = self._vector(tokenize(query))
        qnorm = math.sqrt(sum(v * v for v in qvec.values())) or 1.0
        dot = sum(qvec.get(tok, 0.0) * self.doc_vecs[idx].get(tok, 0.0) for tok in qvec)
        return dot / (qnorm * self.doc_norms[idx])

    def search(self, query: str, k: int, exclude_titles: set[str] | None = None) -> list[tuple[Passage, float]]:
        exclude_titles = exclude_titles or set()
        scored = []
        for idx, passage in enumerate(self.passages):
            if passage.title.lower() in exclude_titles:
                continue
            qvec = self._vector(tokenize(query))
            qnorm = math.sqrt(sum(v * v for v in qvec.values())) or 1.0
            dot = sum(qvec.get(tok, 0.0) * self.doc_vecs[idx].get(tok, 0.0) for tok in qvec)
            scored.append((passage, dot / (qnorm * self.doc_norms[idx])))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:k]


def lexical_jaccard(a: str, b: str) -> float:
    sa, sb = set(tokenize(a)), set(tokenize(b))
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)
