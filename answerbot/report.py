"""Console summary + output files (JSON, CSV, Markdown)."""
from __future__ import annotations

import csv
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from .bot import ANSWERED, PARTIAL, UNANSWERED, Result


def summarize(results: list[Result]) -> dict:
    c = Counter(r.status for r in results)
    reasons = Counter(r.reason for r in results if r.status == UNANSWERED)
    answered = c[ANSWERED] + c[PARTIAL]
    return {
        "total_questions": len(results),
        "answered": answered,
        "answered_fully": c[ANSWERED],
        "answered_partially": c[PARTIAL],
        "could_not_answer": c[UNANSWERED],
        "could_not_answer_reasons": dict(reasons),
        "multi_article_answers": sum(1 for r in results if len(r.sources) > 1),
        "commitments_declined": sum(1 for r in results if r.declined_commitment),
        "answers_with_freshness_note": sum(1 for r in results if r.freshness_note and r.status != UNANSWERED),
        "withheld_by_guards_or_verifier": sum(1 for r in results if r.reason in {"guard_failed", "verifier_rejected"}),
    }


def print_result(r: Result) -> None:
    icon = {"answered": "OK ", "partial": "PART", "unanswered": "NO  "}[r.status]
    print(f"\n[{icon}] {r.id}: {r.question}")
    print("   " + r.answer.replace("\n", "\n   "))
    if r.sources:
        print("   Sources: " + "; ".join(f"{s['title']} [{s['id']}]" for s in r.sources))
    if r.status == "partial" and r.missing_info:
        print(f"   (Not covered: {r.missing_info})")
    if r.status == UNANSWERED:
        print(f"   (reason: {r.reason}{' ' + str(r.guard_flags) if r.guard_flags else ''})")


def print_summary(s: dict) -> None:
    print("\n" + "=" * 62)
    print("SUMMARY")
    print("=" * 62)
    print(f"Questions processed : {s['total_questions']}")
    print(f"Answered            : {s['answered']}  (fully: {s['answered_fully']}, partially: {s['answered_partially']})")
    print(f"Could not answer    : {s['could_not_answer']}")
    for k, v in s["could_not_answer_reasons"].items():
        print(f"    - {k}: {v}")
    print(f"Multi-article answers        : {s['multi_article_answers']}")
    print(f"Promises/guarantees declined : {s['commitments_declined']}")
    print(f"Answers carrying a freshness caveat : {s['answers_with_freshness_note']}")
    print(f"Withheld by guards/verifier  : {s['withheld_by_guards_or_verifier']}")
    print("=" * 62)


def write_outputs(results: list[Result], summary: dict, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    jp, cp, mp = out_dir / "results.json", out_dir / "results.csv", out_dir / "answers.md"

    jp.write_text(json.dumps({"summary": summary, "results": [asdict(r) for r in results]}, indent=2, ensure_ascii=False), encoding="utf-8")

    with cp.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["id", "question", "status", "answer", "sources", "reason", "missing_info", "freshness_note"])
        for r in results:
            w.writerow([r.id, r.question, r.status, r.answer, "; ".join(s["id"] for s in r.sources),
                        r.reason, r.missing_info, r.freshness_note])

    lines = ["# Help Centre Answer Bot - results\n",
             f"**Answered:** {summary['answered']} of {summary['total_questions']}  |  "
             f"**Could not answer:** {summary['could_not_answer']}\n"]
    for r in results:
        lines.append(f"\n## {r.id}. {r.question}\n")
        lines.append(f"*Status: {r.status}{' - ' + r.reason if r.reason else ''}*\n")
        lines.append(r.answer + "\n")
        if r.sources:
            lines.append("**Sources:** " + "; ".join(f"{s['title']} (`{s['id']}`)" for s in r.sources) + "\n")
        if r.status == "partial" and r.missing_info:
            lines.append(f"*Not covered by the articles:* {r.missing_info}\n")
        if r.freshness_note and r.status != UNANSWERED:
            lines.append(f"*Freshness note:* {r.freshness_note}\n")
    mp.write_text("\n".join(lines), encoding="utf-8")
    return [jp, cp, mp]
