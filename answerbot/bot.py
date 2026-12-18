"""The answer pipeline.

question -> retrieve -> (coverage gate) -> grounded LLM answer -> deterministic guards
         -> independent LLM verifier -> answer with citations   (or a safe "I don't know")

Every stage fails closed: if anything looks wrong the customer gets the safe fallback,
never a guess.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path

from . import prompts
from .config import Config
from .guards import check_answer
from .llm import LLM, LLMError
from .loader import Article
from .retrieval import Retriever

FALLBACK = (
    "I'm sorry - I couldn't find a reliable answer to that in our help articles, and I don't want to guess. "
    "I'll pass this to our support team so they can help you properly."
)

# status values
ANSWERED, PARTIAL, UNANSWERED = "answered", "partial", "unanswered"


@dataclass
class Result:
    id: str
    question: str
    status: str                      # answered | partial | unanswered
    answer: str                      # customer-facing text (fallback text if unanswered)
    sources: list[dict] = field(default_factory=list)   # [{"id","title","path"}]
    reason: str = ""                 # why unanswered / downgraded (machine-readable)
    missing_info: str = ""
    freshness_note: str = ""
    declined_commitment: bool = False
    guard_flags: list[str] = field(default_factory=list)
    verifier: dict = field(default_factory=dict)
    retrieved: list[dict] = field(default_factory=list)  # [{"id","score","coverage"}]
    latency_s: float = 0.0


def corpus_version(articles: list[Article]) -> str:
    h = hashlib.sha256()
    for a in sorted(articles, key=lambda a: a.id):
        h.update(a.id.encode() + a.body.encode())
    return h.hexdigest()[:12]


class AnswerBot:
    def __init__(self, articles: list[Article], cfg: Config, llm: LLM | None = None, today: date | None = None):
        self.articles = articles
        self.by_id = {a.id: a for a in articles}
        self.cfg = cfg
        self.llm = llm
        self.retriever = Retriever(articles)
        self.today = today or date.today()
        self.corpus_version = corpus_version(articles)

    # ------------------------------------------------------------------ helpers
    def _render_articles(self, hits) -> str:
        parts = []
        for h in hits:
            a = h.article
            label = a.freshness_label(self.cfg.stale_days, self.today)
            updated = a.updated.isoformat() if a.updated else "unknown"
            body = a.body[: self.cfg.max_article_chars]
            parts.append(
                f'<article id="{a.id}" title="{a.title}" last_updated="{updated}" freshness="{label}">\n{body}\n</article>'
            )
        return "\n\n".join(parts)

    def _source(self, aid: str) -> dict:
        a = self.by_id[aid]
        return {"id": a.id, "title": a.title, "path": a.path}

    def _unanswered(self, qid, question, reason, retrieved=None, **kw) -> Result:
        return Result(id=qid, question=question, status=UNANSWERED, answer=FALLBACK, reason=reason,
                      retrieved=retrieved or [], **kw)

    # ------------------------------------------------------------------ main entry
    def answer(self, question: str, qid: str = "Q?") -> Result:
        t0 = time.time()
        try:
            res = self._answer(question, qid)
        except LLMError as e:
            res = self._unanswered(qid, question, f"llm_error:{str(e)[:120]}")
        res.latency_s = round(time.time() - t0, 2)
        return res

    def _answer(self, question: str, qid: str) -> Result:
        hits = self.retriever.search(question, self.cfg.top_k)
        retrieved = [{"id": h.article.id, "score": round(h.score, 2), "coverage": round(h.coverage, 2)} for h in hits]

        # Gate 1: nothing in the help centre even resembles the question -> don't spend an LLM call, don't guess.
        if not hits or hits[0].coverage < self.cfg.min_coverage:
            return self._unanswered(qid, question, "no_relevant_articles", retrieved)
        if self.llm is None:
            return self._unanswered(qid, question, "retrieval_only_mode", retrieved)

        user = (
            f"Today's date: {self.today.isoformat()}\n\n"
            f"<customer_question>\n{question}\n</customer_question>\n\n"
            f"ARTICLES:\n{self._render_articles(hits)}"
        )
        out = self.llm.structured(
            prompts.ANSWER_SYSTEM, user, "submit_answer",
            "Submit the customer-facing answer with citations.", prompts.ANSWER_SCHEMA,
        )
        coverage = out.get("coverage", "none")
        answer = (out.get("answer") or "").strip()
        cited = [c for c in dict.fromkeys(out.get("citations") or [])]
        common = dict(
            missing_info=out.get("missing_info", ""), freshness_note=out.get("freshness_note", ""),
            declined_commitment=bool(out.get("declined_commitment")),
        )

        # Gate 2: model says the articles don't cover it.
        if coverage == "none" or not answer:
            return self._unanswered(qid, question, "not_covered_by_articles", retrieved, **common)

        # Gate 3: deterministic guards.
        retrieved_ids = [h.article.id for h in hits]
        valid = [c for c in cited if c in self.by_id and c in retrieved_ids]
        source_text = "\n".join(self.by_id[c].body for c in valid)
        flags = check_answer(answer, question, source_text, cited, retrieved_ids)
        outdated_cited = [c for c in valid if self.by_id[c].status == "outdated"]
        if outdated_cited:
            flags.append(f"cites_outdated_article:{','.join(outdated_cited)}")
        if flags:
            return self._unanswered(qid, question, "guard_failed", retrieved, guard_flags=flags, **common)

        # Gate 4: independent verifier pass (second model call, different job).
        verdict: dict = {}
        if self.cfg.verify:
            cited_hits = [h for h in hits if h.article.id in valid]
            vuser = (
                f"<customer_question>\n{question}\n</customer_question>\n\n"
                f"<draft_answer>\n{answer}\n</draft_answer>\n\n"
                f"CITED ARTICLES:\n{self._render_articles(cited_hits)}"
            )
            verdict = self.llm.structured(
                prompts.VERIFY_SYSTEM, vuser, "submit_verdict",
                "Submit whether the draft answer is fully supported.", prompts.VERIFY_SCHEMA,
            )
            if verdict.get("verdict") != "pass":
                return self._unanswered(qid, question, "verifier_rejected", retrieved, verifier=verdict, **common)

        return Result(
            id=qid, question=question, status=ANSWERED if coverage == "full" else PARTIAL,
            answer=answer, sources=[self._source(c) for c in valid], retrieved=retrieved,
            verifier=verdict, **common,
        )

    # ------------------------------------------------------------------ batch
    def run_all(self, questions: list[dict], progress=None) -> list[Result]:
        from concurrent.futures import ThreadPoolExecutor

        def work(q):
            r = self.answer(q["question"], q["id"])
            if progress:
                progress(r)
            return r

        with ThreadPoolExecutor(max_workers=max(1, self.cfg.workers)) as ex:
            return list(ex.map(work, questions))  # keeps input order


def append_log(results: list[Result], bot: AnswerBot, path: Path) -> None:
    """One JSON line per answer: enough to replay, audit and measure (see README design note)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for r in results:
            rec = asdict(r)
            rec.update(ts=time.strftime("%Y-%m-%dT%H:%M:%S"), model=bot.cfg.model, provider=bot.cfg.provider,
                       prompt_version=prompts.PROMPT_VERSION, corpus_version=bot.corpus_version)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
