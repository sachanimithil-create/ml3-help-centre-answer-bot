"""Load help-centre articles and customer questions from disk.

Articles: .md / .txt / .html / .json files (one article per file).
Questions: .txt / .md (one per line), .csv, or .json.

The real article format was not known in advance, so the loader is deliberately
tolerant: it reads an optional front-matter block or "Last updated: ..." lines for
dates and an optional status, and falls back to sensible defaults.
"""
from __future__ import annotations

import csv
import html
import json
import re
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

try:  # python-dateutil is in requirements.txt, but degrade gracefully
    from dateutil import parser as _dateparser
except Exception:  # pragma: no cover
    _dateparser = None

ARTICLE_EXTS = {".md", ".markdown", ".txt", ".html", ".htm", ".json"}
OUTDATED_RE = re.compile(r"\b(deprecated|superseded|archived|outdated|obsolete|retired)\b", re.I)
DATE_LINE_RE = re.compile(
    r"(?:last\s+(?:updated|reviewed|modified|edited)|updated(?:\s+on)?|reviewed|effective(?:\s+from)?|published)"
    r"\s*[:\-–]?\s*([A-Za-z0-9 ,/.\-]{6,30})",
    re.I,
)


@dataclass
class Article:
    id: str
    title: str
    body: str
    path: str = ""
    updated: date | None = None
    status: str = "current"  # "current" | "outdated"
    status_reason: str = ""
    sections: list[tuple[str, str]] = field(default_factory=list)

    def age_days(self, today: date | None = None) -> int | None:
        if not self.updated:
            return None
        return ((today or date.today()) - self.updated).days

    def freshness_label(self, stale_days: int, today: date | None = None) -> str:
        if self.status == "outdated":
            return "OUTDATED"
        age = self.age_days(today)
        if age is not None and age > stale_days:
            return "possibly-stale"
        return "current" if self.updated else "unknown-date"


# --------------------------------------------------------------------------- articles
def _parse_date(text: str) -> date | None:
    text = text.strip().strip(".,")
    if not text:
        return None
    m = re.search(r"\d{4}-\d{2}-\d{2}", text)
    try:
        if m:
            return datetime.strptime(m.group(0), "%Y-%m-%d").date()
        if _dateparser:
            return _dateparser.parse(text, fuzzy=True, default=datetime(2000, 1, 1)).date()
    except (ValueError, OverflowError):
        return None
    return None


def _split_front_matter(text: str) -> tuple[dict[str, str], str]:
    m = re.match(r"^---\s*\n(.*?)\n---\s*\n?", text, re.S)
    if not m:
        return {}, text
    meta = {}
    for line in m.group(1).splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip().lower()] = v.strip().strip("'\"")
    return meta, text[m.end():]


def _strip_html(text: str) -> str:
    text = re.sub(r"(?is)<(script|style).*?</\1>", "", text)
    text = re.sub(r"(?i)<h([1-6])[^>]*>(.*?)</h\1>", lambda m: "\n" + "#" * int(m.group(1)) + " " + m.group(2) + "\n", text)
    text = re.sub(r"(?i)<br\s*/?>|</p>|</li>|</tr>", "\n", text)
    text = re.sub(r"(?i)<li[^>]*>", "- ", text)
    text = re.sub(r"<[^>]+>", "", text)
    return html.unescape(text)


def _split_sections(title: str, body: str) -> list[tuple[str, str]]:
    sections, heading, buf = [], title, []
    for line in body.splitlines():
        if re.match(r"^#{1,4}\s+\S", line):
            if "".join(buf).strip():
                sections.append((heading, "\n".join(buf).strip()))
            heading, buf = line.lstrip("#").strip(), []
        else:
            buf.append(line)
    if "".join(buf).strip():
        sections.append((heading, "\n".join(buf).strip()))
    return sections or [(title, body.strip())]


def parse_article(path: Path) -> Article:
    ext = path.suffix.lower()
    raw = path.read_text(encoding="utf-8", errors="replace")
    meta: dict[str, str] = {}
    aid = path.stem

    if ext == ".json":
        data = json.loads(raw)
        meta = {str(k).lower(): str(v) for k, v in data.items() if not isinstance(v, (dict, list))}
        body = str(data.get("body") or data.get("content") or data.get("text") or "")
        aid = str(data.get("id") or aid)
        title = str(data.get("title") or data.get("name") or aid)
    else:
        if ext in {".html", ".htm"}:
            raw = _strip_html(raw)
        meta, body = _split_front_matter(raw)
        title = meta.get("title", "")
        if not title:
            m = re.search(r"^\s*#\s+(.+)$", body, re.M) or re.search(r"^\s*title\s*:\s*(.+)$", body, re.I | re.M)
            title = m.group(1).strip() if m else (body.strip().splitlines() or [aid])[0].strip()[:120]
        aid = meta.get("id", aid)

    body = body.strip()

    # --- date
    updated = None
    for key in ("last_updated", "updated", "last updated", "date", "last_reviewed", "modified"):
        if meta.get(key):
            updated = _parse_date(meta[key])
            if updated:
                break
    if not updated:
        dates = [_parse_date(m.group(1)) for m in DATE_LINE_RE.finditer("\n".join(body.splitlines()[:25]))]
        dates = [d for d in dates if d]
        updated = max(dates) if dates else None

    # --- status (explicit metadata, or a loud marker in the title / first lines)
    status, reason = "current", ""
    meta_status = meta.get("status", "")
    head = title + "\n" + "\n".join(body.splitlines()[:4])
    if OUTDATED_RE.search(meta_status):
        status, reason = "outdated", f"status: {meta_status}"
    elif OUTDATED_RE.search(head):
        status, reason = "outdated", OUTDATED_RE.search(head).group(0)

    return Article(
        id=aid, title=title, body=body, path=str(path), updated=updated,
        status=status, status_reason=reason, sections=_split_sections(title, body),
    )


def load_articles(folder: str | Path) -> list[Article]:
    folder = Path(folder)
    if not folder.exists():
        raise SystemExit(f"Articles folder not found: {folder}")
    files = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in ARTICLE_EXTS and not p.name.startswith("."))
    if not files:
        raise SystemExit(
            f"No articles found in '{folder}'.\n"
            "Copy the 40 help-centre articles (.md/.txt/.html/.json) into that folder, "
            "or run with --sample to try the bundled sample data."
        )
    arts, seen = [], set()
    for p in files:
        a = parse_article(p)
        if a.id in seen:  # make ids unique if two files share a stem
            a.id = f"{a.id}-{len(seen)}"
        seen.add(a.id)
        arts.append(a)
    return arts


# --------------------------------------------------------------------------- questions
_NUM_PREFIX = re.compile(r"^\s*(?:Q\s*)?\d+\s*[.):\-]\s*", re.I)


def load_questions(path: str | Path) -> list[dict]:
    """Return a list of {"id": str, "question": str}."""
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"Questions file not found: {path}")
    ext = path.suffix.lower()
    items: list[dict] = []

    if ext == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data = data.get("questions", list(data.values()))
        for i, q in enumerate(data, 1):
            if isinstance(q, str):
                items.append({"id": f"Q{i}", "question": q.strip()})
            else:
                text = q.get("question") or q.get("text") or q.get("query") or ""
                items.append({"id": str(q.get("id", f"Q{i}")), "question": str(text).strip()})
    elif ext == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        if rows:
            cols = {c.lower(): c for c in rows[0].keys()}
            qcol = next((cols[c] for c in ("question", "text", "query", "message") if c in cols), list(rows[0].keys())[-1])
            icol = cols.get("id")
            for i, r in enumerate(rows, 1):
                items.append({"id": str(r[icol]) if icol else f"Q{i}", "question": (r[qcol] or "").strip()})
    else:  # .txt / .md
        n = 0
        for line in path.read_text(encoding="utf-8").splitlines():
            line = _NUM_PREFIX.sub("", line.strip().lstrip("-*• ").strip())
            if line and not line.startswith("#"):
                n += 1
                items.append({"id": f"Q{n}", "question": line})

    items = [q for q in items if q["question"]]
    if not items:
        raise SystemExit(f"No questions found in {path}")
    return items


def find_questions_file(root: Path) -> Path | None:
    for base in (root, root / "data"):
        for pat in ("questions.json", "questions.csv", "questions.txt", "questions.md", "*question*.*"):
            hits = sorted(base.glob(pat))
            if hits:
                return hits[0]
    return None
