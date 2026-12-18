"""Upload-safe loaders for PDF, TXT, and DOCX documents."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import hashlib
import re

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".docx"}
MAX_FILE_BYTES = 25 * 1024 * 1024


@dataclass
class LoadedDocument:
    filename: str
    document_id: str
    text: str
    pages: dict[int, str]
    file_size: int
    sha256: str


def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n[ \t]*\n+", "\n\n", text)
    return text.strip()


def validate_upload(filename: str, size: int) -> None:
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file format '{suffix or '<none>'}'. Upload PDF, TXT, or DOCX.")
    if size <= 0:
        raise ValueError("The uploaded document is empty.")
    if size > MAX_FILE_BYTES:
        raise ValueError("The uploaded document exceeds the 25 MB size limit.")


def load_pdf(path: Path) -> tuple[str, dict[int, str]]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError("PyPDF is not installed.") from exc

    try:
        reader = PdfReader(str(path))
        pages = {}
        for number, page in enumerate(reader.pages, start=1):
            try:
                page_text = page.extract_text() or ""
            except Exception:
                page_text = ""
            if page_text.strip():
                pages[number] = clean_text(page_text)
        text = "\n\n".join(pages.values())
        if not text.strip():
            raise ValueError("No readable text could be extracted from the PDF.")
        return text, pages
    except ValueError:
        raise
    except Exception as exc:
        raise RuntimeError(f"Failed to extract text from PDF: {exc}") from exc


def load_txt(path: Path) -> tuple[str, dict[int, str]]:
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        text = path.read_text(encoding="utf-8", errors="replace")
    text = clean_text(text)
    if not text:
        raise ValueError("The TXT document contains no readable text.")
    return text, {1: text}


def load_docx(path: Path) -> tuple[str, dict[int, str]]:
    try:
        from docx import Document
    except ImportError as exc:
        raise RuntimeError("python-docx is not installed.") from exc
    try:
        document = Document(str(path))
    except Exception as exc:
        raise RuntimeError(f"Failed to read DOCX document: {exc}") from exc
    parts = [p.text for p in document.paragraphs if p.text.strip()]
    for table in document.tables:
        for row in table.rows:
            parts.append(" | ".join(cell.text.strip() for cell in row.cells if cell.text.strip()))
    text = clean_text("\n".join(parts))
    if not text:
        raise ValueError("The DOCX document contains no readable text.")
    return text, {1: text}


def load_document(path: str | Path) -> LoadedDocument:
    path = Path(path)
    validate_upload(path.name, path.stat().st_size)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        text, pages = load_pdf(path)
    elif suffix == ".txt":
        text, pages = load_txt(path)
    else:
        text, pages = load_docx(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return LoadedDocument(
        filename=path.name,
        document_id=digest[:16],
        text=text,
        pages=pages,
        file_size=path.stat().st_size,
        sha256=digest,
    )
