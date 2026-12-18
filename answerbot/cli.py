from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .bot import AnswerBot, append_log
from .config import ROOT, Config
from .llm import LLM
from .loader import find_questions_file, load_articles, load_questions
from .report import print_result, print_summary, summarize, write_outputs


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Hearth Fibre help-centre answer bot")
    p.add_argument("--articles", help="folder with the help-centre articles (default: ./articles)")
    p.add_argument("--questions", help="questions file: .txt/.csv/.json (default: auto-detect)")
    p.add_argument("--out", default=str(ROOT / "output"), help="output folder (default: ./output)")
    p.add_argument("--sample", action="store_true", help="use the bundled sample articles + questions")
    p.add_argument("--limit", type=int, help="only answer the first N questions")
    p.add_argument("--ask", metavar="QUESTION", help="answer one question and exit")
    p.add_argument("--chat", action="store_true", help="interactive chat in the terminal")
    p.add_argument("--no-verify", action="store_true", help="skip the verifier pass (cheaper, less safe)")
    p.add_argument("--retrieval-only", action="store_true", help="no LLM / no API key: just show which articles are retrieved")
    p.add_argument("--workers", type=int, help="parallel questions (default from .env or 4)")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    cfg = Config.from_env()
    if args.no_verify:
        cfg.verify = False
    if args.workers:
        cfg.workers = args.workers

    art_dir = ROOT / "sample_data" / "articles" if args.sample else Path(args.articles or ROOT / "articles")
    articles = load_articles(art_dir)
    print(f"Loaded {len(articles)} articles from {art_dir}")
    outdated = [a.id for a in articles if a.status == "outdated"]
    stale = [a.id for a in articles if a.freshness_label(cfg.stale_days) == "possibly-stale"]
    if outdated:
        print(f"  flagged OUTDATED: {', '.join(outdated)}")
    if stale:
        print(f"  flagged possibly-stale (> {cfg.stale_days} days old): {', '.join(stale)}")

    llm = None if args.retrieval_only else LLM(cfg)
    bot = AnswerBot(articles, cfg, llm)

    if args.retrieval_only and not (args.ask or args.chat):
        pass  # handled below, prints per-question retrieval

    # ---- single question / chat
    if args.ask or args.chat:
        def one(q):
            r = bot.answer(q, "Q")
            print_result(r)
        if args.ask:
            one(args.ask)
            return 0
        print("Type a question (empty line to quit).")
        while True:
            try:
                q = input("\nYou: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not q:
                break
            one(q)
        return 0

    # ---- batch
    if args.questions:
        qpath = Path(args.questions)
    elif args.sample:
        qpath = ROOT / "sample_data" / "questions.txt"
    else:
        qpath = find_questions_file(ROOT)
        if not qpath:
            raise SystemExit("No questions file found. Put it at ./questions.json|csv|txt (or ./data/) or pass --questions PATH")
    questions = load_questions(qpath)
    if args.limit:
        questions = questions[: args.limit]
    print(f"Loaded {len(questions)} questions from {qpath}\n")

    if args.retrieval_only:
        for q in questions:
            hits = bot.retriever.search(q["question"], cfg.top_k)
            top = ", ".join(f"{h.article.id}({h.score:.1f}, cov {h.coverage:.2f})" for h in hits) or "-"
            gate = "NO MATCH" if not hits or hits[0].coverage < cfg.min_coverage else "match"
            print(f"{q['id']:>4} [{gate}] {q['question'][:70]}\n       -> {top}")
        return 0

    done = {"n": 0}

    def progress(r):
        done["n"] += 1
        print(f"  [{done['n']}/{len(questions)}] {r.id} -> {r.status}", flush=True)

    results = bot.run_all(questions, progress)
    for r in results:
        print_result(r)
    summary = summarize(results)
    print_summary(summary)
    files = write_outputs(results, summary, Path(args.out))
    append_log(results, bot, ROOT / "logs" / "answers.jsonl")
    print("Wrote: " + ", ".join(str(f) for f in files))
    return 0


if __name__ == "__main__":
    sys.exit(main())
