"""Deterministic safety checks that run on every model answer, independent of the LLM.

They are intentionally simple and conservative. If one fires, the answer is withheld.
"""
from __future__ import annotations

import re

# Words that signal a commitment. Allowed only if the cited articles use the same word.
PROMISE_TERMS = [
    "guarantee", "guaranteed", "promise", "promised", "definitely", "for sure", "certainly will",
    "100%", "i assure", "i will make sure", "we will refund", "we'll refund", "compensat", "credit your", "waive",
    "free of charge", "no charge", "by tomorrow", "within the hour", "we will fix", "we'll fix",
]

_UNIT = r"(?:%|mbps|gbps|mb|gb|hours?|hrs?|days?|minutes?|mins?|weeks?|months?|years?|pm|am)"
NUMBER_RE = re.compile(rf"([£$€₹]\s?\d[\d,]*(?:\.\d+)?|\d[\d,]*(?:\.\d+)?\s?{_UNIT}\b)", re.I)


_UNIT_MAP = {"hr": "hour", "hrs": "hour", "min": "minute", "mins": "minute", "mb": "mb", "gb": "gb", "mbps": "mbps", "gbps": "gbps"}


def _norm(s: str) -> str:
    """'24 Hours' -> '24hour', '\u00a310.50' -> '\u00a310.50', '1,000 mbps' -> '1000mbps'."""
    s = re.sub(r"\s+", "", s.lower().replace(",", ""))
    m = re.match(r"^([^\d]*\d+(?:\.\d+)?)(.*)$", s)
    if not m:
        return s
    num, unit = m.groups()
    unit = _UNIT_MAP.get(unit, unit[:-1] if unit.endswith("s") and unit not in ("mbps", "gbps") else unit)
    return num + unit


def numbers_in(text: str) -> set[str]:
    return {_norm(m.group(0)) for m in NUMBER_RE.finditer(text)}


def check_answer(answer: str, question: str, source_text: str, cited_ids: list[str], retrieved_ids: list[str]) -> list[str]:
    """Return a list of problems (empty list = guards passed)."""
    problems: list[str] = []

    bad_ids = [c for c in cited_ids if c not in retrieved_ids]
    if bad_ids:
        problems.append(f"cites_unknown_article:{','.join(bad_ids)}")
    if not cited_ids:
        problems.append("no_citation")

    src_lower = source_text.lower()
    ans_lower = answer.lower()
    q_lower = question.lower()

    # promise language that is not present in the cited articles
    for term in PROMISE_TERMS:
        if term in ans_lower and term not in src_lower:
            problems.append(f"unsupported_commitment:{term}")

    # every figure in the answer must appear in the cited articles (or be quoted from the customer)
    allowed = numbers_in(source_text) | numbers_in(question)
    allowed_flat = set(allowed)
    for n in numbers_in(answer):
        if n not in allowed_flat:
            problems.append(f"ungrounded_number:{n}")

    return problems
