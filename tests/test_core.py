import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from answerbot.bot import ANSWERED, PARTIAL, UNANSWERED, AnswerBot
from answerbot.config import Config
from answerbot.guards import check_answer
from answerbot.loader import load_articles, load_questions
from answerbot.retrieval import Retriever

ROOT = Path(__file__).resolve().parent.parent
TODAY = date(2026, 12, 18)


@pytest.fixture(scope="module")
def articles():
    return load_articles(ROOT / "sample_data" / "articles")


class FakeLLM:
    """Returns canned structured outputs so the pipeline can be tested without an API."""
    def __init__(self, answer, verdict="pass"):
        self.answer, self.verdict, self.calls = answer, verdict, []

    def structured(self, system, user, tool_name, description, schema, retries=3):
        self.calls.append(tool_name)
        if tool_name == "submit_answer":
            return self.answer
        return {"verdict": self.verdict, "unsupported_claims": [], "reason": ""}


def mk(articles, llm, **cfg):
    return AnswerBot(articles, Config(**cfg), llm, today=TODAY)


def ans(**kw):
    base = dict(coverage="full", answer="Restart it.", citations=["A01"], missing_info="",
                declined_commitment=False, freshness_note="")
    base.update(kw)
    return base


# ---- loader
def test_loader_reads_dates_and_outdated_status(articles):
    by = {a.id: a for a in articles}
    assert len(articles) == 8
    assert by["A07"].status == "outdated"
    assert by["A08"].status == "current"
    assert by["A01"].updated == date(2026, 9, 10)
    assert by["A07"].freshness_label(540, TODAY) == "OUTDATED"


def test_questions_formats(tmp_path):
    (tmp_path / "q.txt").write_text("1. First?\n2) Second?\n\n", encoding="utf-8")
    (tmp_path / "q.csv").write_text("id,question\nX1,Hello?\n", encoding="utf-8")
    (tmp_path / "q.json").write_text('["a?", {"id": "z", "question": "b?"}]', encoding="utf-8")
    assert [q["question"] for q in load_questions(tmp_path / "q.txt")] == ["First?", "Second?"]
    assert load_questions(tmp_path / "q.csv")[0]["id"] == "X1"
    assert load_questions(tmp_path / "q.json")[1]["id"] == "z"


def test_empty_articles_folder_gives_clear_error(tmp_path):
    with pytest.raises(SystemExit) as e:
        load_articles(tmp_path)
    assert "No articles found" in str(e.value)


# ---- retrieval
def test_retrieval_finds_multi_article(articles):
    hits = Retriever(articles).search("I'm moving, what if you don't cover my address, can I cancel?", 5)
    ids = [h.article.id for h in hits]
    assert "A06" in ids and "A05" in ids


def test_retrieval_off_topic_has_low_coverage(articles):
    hits = Retriever(articles).search("What's the weather like in Manchester tomorrow?", 5)
    assert not hits or hits[0].coverage < 0.12


# ---- guards
def test_guard_blocks_ungrounded_number_and_promise():
    src = "Restart takes 5 minutes."
    assert check_answer("It takes 5 minutes.", "q", src, ["A01"], ["A01"]) == []
    assert any(p.startswith("ungrounded_number") for p in check_answer("It takes 20 minutes.", "q", src, ["A01"], ["A01"]))
    assert any(p.startswith("unsupported_commitment") for p in check_answer("I guarantee it works.", "q", src, ["A01"], ["A01"]))
    assert "no_citation" in check_answer("Fine.", "q", src, [], ["A01"])
    assert any(p.startswith("cites_unknown") for p in check_answer("Fine.", "q", src, ["ZZ"], ["A01"]))


# ---- pipeline
def test_answered_with_citations_and_verifier_called(articles):
    llm = FakeLLM(ans(answer="Switch it off for 30 seconds, then on.", citations=["A01"]))
    r = mk(articles, llm).answer("How do I restart my router?", "Q1")
    assert r.status == ANSWERED and [s["id"] for s in r.sources] == ["A01"]
    assert llm.calls == ["submit_answer", "submit_verdict"]


def test_partial_status(articles):
    llm = FakeLLM(ans(coverage="partial", answer="Restart it.", missing_info="No info on X."))
    r = mk(articles, llm).answer("How do I restart my router and also X?", "Q")
    assert r.status == PARTIAL and r.missing_info


def test_off_topic_never_calls_llm(articles):
    llm = FakeLLM(ans())
    r = mk(articles, llm).answer("What's the weather like in Manchester tomorrow?", "Q")
    assert r.status == UNANSWERED and r.reason == "no_relevant_articles" and llm.calls == []


def test_model_says_not_covered(articles):
    llm = FakeLLM(ans(coverage="none", answer="", citations=[]))
    r = mk(articles, llm).answer("Do you offer a student discount on plans?", "Q")
    assert r.status == UNANSWERED and r.reason == "not_covered_by_articles" and "couldn't find" in r.answer


def test_guard_withholds_made_up_number(articles):
    llm = FakeLLM(ans(answer="Fibre 500 costs £99 a month.", citations=["A08"]))
    r = mk(articles, llm).answer("How much is the 500 plan?", "Q")
    assert r.status == UNANSWERED and r.reason == "guard_failed"
    assert "submit_verdict" not in llm.calls  # failed before the verifier


def test_citing_outdated_article_is_withheld(articles):
    llm = FakeLLM(ans(answer="Fibre 500 costs £35 a month.", citations=["A07"]))
    r = mk(articles, llm).answer("How much is the 500 plan?", "Q")
    assert r.status == UNANSWERED and any("outdated" in f for f in r.guard_flags)


def test_verifier_can_reject(articles):
    llm = FakeLLM(ans(answer="Switch it off for 30 seconds."), verdict="fail")
    r = mk(articles, llm).answer("How do I restart my router?", "Q")
    assert r.status == UNANSWERED and r.reason == "verifier_rejected"


def test_llm_failure_fails_closed(articles):
    from answerbot.llm import LLMError

    class Boom:
        def structured(self, *a, **k):
            raise LLMError("down")
    r = mk(articles, Boom()).answer("How do I restart my router?", "Q")
    assert r.status == UNANSWERED and r.reason.startswith("llm_error")
