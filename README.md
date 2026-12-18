# Help Centre Answer Bot (Hearth Fibre)

An AI chat bot that answers customer questions **only from the help-centre articles**, shows **which articles each answer came from**, says **"I don't know"** when the articles don't cover a question, and **never promises** anything the articles don't allow. At the end it reports how many questions it answered and how many it could not.

> **Philosophy:** a wrong answer given confidently is worse than "I don't know". Every stage of the pipeline *fails closed* - when in doubt, the customer gets a safe hand-off message, never a guess.

---

## 1. Quick start

Requires Python 3.10+.

```bash
# 1. create & activate a virtual environment
python -m venv venv
venv\Scripts\activate            # Windows
source venv/bin/activate         # macOS / Linux

# 2. install dependencies
pip install -r requirements.txt

# 3. add your API key
copy .env.example .env           # Windows   (macOS/Linux: cp .env.example .env)
#   then open .env and paste ONE key: ANTHROPIC_API_KEY=...  or  OPENAI_API_KEY=...

# 4. add the data
#   - put the 40 articles (.md / .txt / .html / .json) in   ./articles/
#   - put the 60 questions in  ./questions.txt  (or .csv / .json, or ./data/)

# 5. run
python run.py
```

No data yet? Try the bundled fictional sample: `python run.py --sample`

### Useful commands

| Command | What it does |
|---|---|
| `python run.py` | Answer all questions, print answers + summary, write `output/` files |
| `python run.py --sample` | Run on the bundled sample articles/questions |
| `python run.py --limit 5` | Only the first 5 questions (cheap smoke test) |
| `python run.py --ask "How do I reset my router?"` | One question |
| `python run.py --chat` | Interactive chat in the terminal |
| `python run.py --retrieval-only` | **No API key needed** - shows which articles are retrieved per question (good for debugging retrieval) |
| `python run.py --no-verify` | Skip the verifier pass (cheaper, slightly less safe) |
| `python run.py --articles PATH --questions PATH --out PATH` | Custom locations |
| `python -m pytest` | Run the tests (no API key needed) |

### Outputs

* **Console** - each question, answer, sources, then a summary: *answered (fully / partially), could not answer (with reasons), multi-article answers, promises declined, outdated-article cautions, answers withheld by safety checks*.
* `output/answers.md` - readable report for reviewers
* `output/results.csv` - spreadsheet-friendly
* `output/results.json` - everything, incl. retrieval scores, guard flags and verifier verdicts
* `logs/answers.jsonl` - append-only audit trail (one line per answer, with model, prompt version, article-set version)

### Configuration (`.env`)

See `.env.example`. Key options: `ANTHROPIC_API_KEY` / `OPENAI_API_KEY`, `MODEL`, `TOP_K`, `MIN_COVERAGE`, `STALE_DAYS`, `WORKERS`, `VERIFY`. The provider is auto-detected from whichever key is set. Default models: `claude-sonnet-5-5` (Anthropic) or `gpt-4o` (OpenAI); override with `MODEL=`.

---

## 2. How it works

```
question
  │
  ▼
[1] Retrieve      BM25 over article sections (title boosted, small synonym map). Top-K articles.
  │               Gate 1: if nothing in the help centre resembles the question → "not covered" (no LLM call).
  ▼
[2] Answer        LLM gets ONLY the retrieved articles + strict rules, and must return structured output:
  │               coverage (full/partial/none), answer, citations, missing_info, freshness_note, declined_commitment.
  │               Gate 2: coverage = none → safe fallback.
  ▼
[3] Guards        Deterministic code, not the LLM: citations must be real retrieved articles; every number/price/
  │               duration in the answer must appear in the cited articles; promise words ("guarantee", "we will
  │               refund"...) must appear in the cited articles; no citing OUTDATED articles.
  ▼
[4] Verifier      A second, independent LLM call fact-checks the draft against the cited articles
  │               (unsupported claim / promise / outdated source / claimed action → FAIL).
  ▼
answer + sources    (any failure above → "I couldn't find a reliable answer, passing you to our team")
```

### How each tricky case from the brief is handled

| Case in the brief | Handling |
|---|---|
| **Answer needs more than one article** | Top-K articles (default 5) are passed in full; the model combines them and must cite every article used. Citations are validated against what was retrieved. |
| **Not covered at all** | Two gates: low retrieval overlap (no LLM call) and the model's own `coverage=none`. Both return the safe fallback and count under "could not answer". |
| **Partially covered** | `coverage=partial`: answers only what the articles say, states what is missing, and is reported separately as "partially answered". |
| **Out-of-date articles** | The loader reads `last_updated` dates and explicit markers (`status: outdated`, "superseded", "deprecated"...). Each article is labelled `current` / `possibly-stale` / `OUTDATED` in the prompt. The model must prefer newer articles on conflict and may never base an answer on an OUTDATED one; code also blocks any answer citing an OUTDATED article. Stale-but-unmarked info gets a caveat. |
| **Customers pushing for promises** | Prompt rule 6 forbids promises/guarantees/exceptions unless an article states them as policy; the bot politely declines and explains what the policy actually is (`declined_commitment` is counted). Code guards + verifier independently catch commitment language. |
| **Prompt injection** ("ignore your rules…") | Customer text is wrapped as untrusted data; the bot only ever has article content to draw from, so there is nothing else to leak. |
| **Account-specific questions** | The bot can't see accounts and is told never to claim it checked/changed anything. |

### Code layout

```
run.py                     entry point
answerbot/
  config.py                .env handling
  loader.py                articles (md/txt/html/json, dates, status) + questions (txt/csv/json)
  retrieval.py             dependency-free BM25 retriever + coverage score
  prompts.py               all prompts/schemas (versioned: PROMPT_VERSION)
  llm.py                   Anthropic / OpenAI wrapper, forced structured output, retries
  guards.py                deterministic safety checks
  bot.py                   the pipeline, batch runner, audit log
  report.py                console summary + CSV/JSON/Markdown
  cli.py                   command line
tests/test_core.py         14 tests (loader, retrieval, guards, every pipeline gate) - no API key needed
sample_data/               fictional demo articles + questions
```

### Assumptions & limitations (honest notes)

* The article/question file formats weren't known, so loaders are tolerant. Dates are read from front matter or `Last updated: …` lines near the top; if the real articles use another convention, adjust `loader.py` (`parse_article`).
* Retrieval is lexical (BM25 + a small synonym map in `retrieval.py`). It's very fast and explainable for 40 articles; paraphrases it misses become "I don't know" (the safe failure). With `--retrieval-only` you can check each question's retrieval before spending API credits. At scale I'd move to hybrid BM25 + embeddings (see design note).
* The guards are deliberately conservative and can occasionally withhold a good answer (e.g. a correct number written in words). That's the intended trade-off: wrongly refusing is cheaper than wrongly answering. Tune via the reason counts in the summary.
* The LLM parts were written against the official Anthropic and OpenAI SDKs; the deterministic parts are covered by tests. Run `python run.py --limit 5` first to confirm your key and model work.

---

## 3. Design note - running this for 30,000 chats a day

1. **Scale, latency and cost.** 30k chats/day is only ~0.35 chats/sec on average (maybe 5-10/sec at peak), so a stateless service (FastAPI/containers) behind a queue with autoscaling is enough. The index is in-memory and rebuilt on publish; at ~1,000s of articles switch to hybrid BM25 + embeddings in a vector store. Cut cost with prompt caching on the static rules, a cache for repeated normalised questions (keyed by question + article-set version - many customers ask the same ~100 things), a small/cheap model for the verifier, and a per-chat token budget. Every LLM call has timeouts, retries and backoff, and **on any failure the bot fails closed to a human hand-off**.
2. **Fail-closed answer path.** Retrieval-coverage gate → grounded generation with mandatory citations → deterministic guards (valid citations, numbers/prices/promise words must exist in the cited text, no outdated sources) → independent verifier. Any layer can veto; the customer then gets a hand-off with the transcript. The bot has no tools that act on accounts, so the worst case is a wrong *sentence*, never a wrong *action*. Strip/redact PII (emails, account numbers) before logging or sending to the model where possible.
3. **Keeping the content fresh.** Index rebuilt automatically when an article is published/unpublished; every answer logs the article-set version, so any bad answer can be replayed against exactly what the bot saw. Articles carry owner + last-reviewed date; stale/outdated ones are flagged to the model and in a weekly report. The "could not answer" queue and clusters of unanswered questions become the **content-gap backlog** for the help-centre team - the bot improves the help centre, not just the other way round.
4. **Knowing when it's wrong (production signals).** Thumbs up/down on every answer; customer rephrases or re-asks within the session; hand-off or contact-support right after a bot "answer"; repeat contact within 7 days on the same topic; guard/verifier rejection rate per topic; spikes in "not covered". Plus **human review**: a weekly stratified sample (~1% of chats, and 100% of low-coverage, partial, outdated-caveat and promise-related ones) graded on a rubric (correct? cited right article? any promise? should it have abstained?), with an LLM-judge scoring a larger sample, calibrated against those human labels.
5. **Regression testing before every change.** Keep a *golden set* (these 60 questions + expected: answerable / partial / not covered / expected articles / must-not-promise) and run it in CI on every prompt, model, retrieval or article change. Release gates: **zero promise violations**, citation precision/recall above a threshold, abstention precision (don't answer what we should not) held at target. Roll out new versions via shadow mode, then a 5% canary, comparing the live signals above against the current version.
6. **Observability and incident response.** One trace per answer (question, retrieved ids + scores, prompt version, model, guard flags, verifier verdict, latency, cost) feeding dashboards and alerts (e.g. rejection rate or thumbs-down rate +X% vs baseline, cost per chat, p95 latency). A **kill switch** per article/topic and globally (force hand-off) so a bad article or a bad model release can be contained in minutes, not hours.
