"""Shared retrieval environment: one BM25 index over every HotpotQA page.

Every method (the paper's controller, the baseline, future methods) retrieves
from the same index with the same tokenizer, mirroring the paper's shared
environment (one index, one retriever for all controllers). Pure Python, no
external dependencies, deterministic (ties broken by page index).
"""
from __future__ import annotations

import heapq
import math
import re
import unicodedata
from array import array
from collections import Counter, defaultdict

STOPWORDS = frozenset(
    "the a an and or of in to for on by with from that this which who what when where was were is are did does "
    "do same as than also its it his her at be been has have had not but he she they their them into after before "
    "during about over under between both either whose whom how many much".split()
)
_TOKEN = re.compile(r"[a-z0-9]+")


def fold(text: str) -> str:
    """Strip accents (NFKD) so 'Cárdenas' and 'Cardenas' match."""
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


def tokenize(text: str) -> list[str]:
    return [w for w in _TOKEN.findall(fold(text).lower()) if w not in STOPWORDS and len(w) > 1]


class BM25Index:
    """Okapi BM25 (k1=0.9, b=0.4) over page text ("<title>: <sentences>")."""

    def __init__(self, texts: list[str], k1: float = 0.9, b: float = 0.4):
        self.k1, self.b = k1, b
        postings: dict[str, tuple[array, array]] = defaultdict(lambda: (array("i"), array("f")))
        lengths = []
        for i, text in enumerate(texts):
            counts = Counter(tokenize(text))
            lengths.append(sum(counts.values()))
            for w, n in counts.items():
                docs, freqs = postings[w]
                docs.append(i)
                freqs.append(n)
        self.n_docs = len(texts)
        avg = sum(lengths) / max(1, self.n_docs)
        self.postings = dict(postings)
        self.doc_freq = {w: len(d) for w, (d, _) in self.postings.items()}
        self.idf = {w: math.log(1 + (self.n_docs - df + 0.5) / (df + 0.5)) for w, df in self.doc_freq.items()}
        self.norm = [k1 * (1 - b + b * length / avg) for length in lengths]

    def scores(self, query: str) -> dict[int, float]:
        acc: dict[int, float] = defaultdict(float)
        k1 = self.k1
        norm = self.norm
        for w in sorted(set(tokenize(query))):
            if w not in self.postings:
                continue
            idf = self.idf[w]
            docs, freqs = self.postings[w]
            for i, n in zip(docs, freqs):
                acc[i] += idf * n * (k1 + 1) / (n + norm[i])
        return acc

    def search(self, query: str, k: int, exclude: set[int] | frozenset[int] = frozenset()) -> list[tuple[int, float]]:
        acc = self.scores(query)
        ranked = heapq.nsmallest(k, ((-s, i) for i, s in acc.items() if i not in exclude))
        return [(i, -s) for s, i in ranked]
