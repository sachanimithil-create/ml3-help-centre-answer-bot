"""Simple local RAG evaluation metrics."""
from __future__ import annotations

import re


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def retrieval_relevance(question: str, chunks: list[dict]) -> float:
    if not chunks:
        return 0.0
    query = _tokens(question)
    if not query:
        return 0.0
    scores = [len(query & _tokens(c.get("text", ""))) / len(query) for c in chunks]
    return round(sum(scores) / len(scores), 3)


def answer_relevance(question: str, answer: str) -> float:
    query = _tokens(question)
    answer_tokens = _tokens(answer)
    if not query or not answer_tokens:
        return 0.0
    return round(len(query & answer_tokens) / len(query), 3)


def answer_support(answer: str, chunks: list[dict]) -> float:
    answer_tokens = _tokens(answer)
    context_tokens = set()
    for chunk in chunks:
        context_tokens.update(_tokens(chunk.get("text", "")))
    if not answer_tokens:
        return 0.0
    return round(len(answer_tokens & context_tokens) / len(answer_tokens), 3)


def evaluate(question: str, answer: str, chunks: list[dict]) -> dict:
    return {
        "retrieval_relevance": retrieval_relevance(question, chunks),
        "answer_relevance": answer_relevance(question, answer),
        "context_relevance": retrieval_relevance(question, chunks),
        "answer_support": answer_support(answer, chunks),
    }
