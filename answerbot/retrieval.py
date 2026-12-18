"""Small, dependency-free BM25 retriever over article sections.

With only ~40 articles this is fast, explainable and easy to debug. At larger scale
it would become one half of a hybrid (BM25 + embeddings) retriever - see README.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

from .loader import Article

STOPWORDS = set("""
a an the and or but if then so of to in on at by for from with without about as is are was were be been being do does did
doing have has had having i me my mine we our you your it its this that these those there here what which who whom when
where why how can could should would will shall may might must not no yes please hi hello hey thanks thank just very
get got getting want need like know tell let am im ive can't cant dont don't isnt
""".split())

# Light domain synonyms so that "hub" finds "router" etc. Extend with real vocabulary.
SYNONYMS = {
    "hub": "router", "modem": "router", "box": "router",
    "wireless": "wifi", "wi-fi": "wifi",
    "invoice": "bill", "billing": "bill", "bills": "bill", "payment": "pay", "paying": "pay", "paid": "pay",
    "cancel": "cancel", "cancelling": "cancel", "cancellation": "cancel", "terminate": "cancel", "leave": "cancel",
    "relocate": "move", "moving": "move", "moved": "move",
    "slow": "speed", "speeds": "speed", "faster": "speed",
    "outage": "outage", "down": "outage", "offline": "outage",
    "engineer": "engineer", "technician": "engineer", "installer": "engineer",
    "refund": "refund", "reimburse": "refund",
}

_TOKEN = re.compile(r"[a-z0-9]+")


def _stem(t: str) -> str:
    for suf in ("ingly", "ing", "edly", "ed", "es", "s"):
        if t.endswith(suf) and len(t) - len(suf) >= 3:
            return t[: -len(suf)]
    return t


def tokenize(text: str) -> list[str]:
    text = text.lower().replace("wi-fi", "wifi").replace("wi fi", "wifi")
    out = []
    for t in _TOKEN.findall(text):
        if t in STOPWORDS:
            continue
        t = SYNONYMS.get(t, t)
        t = SYNONYMS.get(_stem(t), _stem(t))
        out.append(t)
    return out


@dataclass
class Hit:
    article: Article
    score: float
    coverage: float  # share of (idf-weighted) question terms found in this article
    best_section: str


@dataclass
class _Chunk:
    article_idx: int
    heading: str
    tf: Counter
    length: int


class Retriever:
    def __init__(self, articles: list[Article], k1: float = 1.5, b: float = 0.75):
        self.articles = articles
        self.k1, self.b = k1, b
        self.chunks: list[_Chunk] = []
        df: Counter = Counter()
        for i, a in enumerate(articles):
            for heading, text in a.sections:
                # title is repeated so that title words matter in every section
                toks = tokenize(f"{a.title} {a.title} {heading} {text}")
                self.chunks.append(_Chunk(i, heading, Counter(toks), len(toks)))
                df.update(set(toks))
        self.N = len(self.chunks)
        self.avgdl = sum(c.length for c in self.chunks) / max(self.N, 1)
        self.idf = {t: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for t, n in df.items()}
        self.max_idf = max(self.idf.values(), default=1.0)
        self.article_terms = [set() for _ in articles]
        for c in self.chunks:
            self.article_terms[c.article_idx].update(c.tf)

    def _score_chunk(self, c: _Chunk, q_terms: list[str]) -> float:
        s = 0.0
        for t in q_terms:
            f = c.tf.get(t, 0)
            if f:
                s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * c.length / self.avgdl))
        return s

    def search(self, query: str, top_k: int = 5) -> list[Hit]:
        q_terms = list(dict.fromkeys(tokenize(query)))
        if not q_terms:
            return []
        per_article: dict[int, list[tuple[float, str]]] = defaultdict(list)
        for c in self.chunks:
            s = self._score_chunk(c, q_terms)
            if s > 0:
                per_article[c.article_idx].append((s, c.heading))

        total_idf = sum(self.idf.get(t, self.max_idf) for t in q_terms)  # unknown words count as rare
        hits = []
        for idx, scored in per_article.items():
            scored.sort(reverse=True)
            score = scored[0][0] + (0.25 * scored[1][0] if len(scored) > 1 else 0.0)
            matched = sum(self.idf[t] for t in q_terms if t in self.article_terms[idx])
            hits.append(Hit(self.articles[idx], score, matched / total_idf if total_idf else 0.0, scored[0][1]))
        hits.sort(key=lambda h: h.score, reverse=True)
        hits = hits[:top_k]
        if hits:  # drop long-tail noise
            hits = [h for h in hits if h.score >= 0.2 * hits[0].score]
        return hits
