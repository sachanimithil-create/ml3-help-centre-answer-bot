from pathlib import Path

import pytest

from answerbot.document_loader import load_document, validate_upload
from answerbot.text_splitter import split_loaded_document


def test_validate_upload_rejects_bad_format():
    with pytest.raises(ValueError, match="Unsupported"):
        validate_upload("notes.md", 100)


def test_validate_upload_rejects_empty_file():
    with pytest.raises(ValueError, match="empty"):
        validate_upload("notes.txt", 0)


def test_txt_loader_and_splitter(tmp_path):
    path = tmp_path / "guide.txt"
    path.write_text("## Reset\n\nWait 30 seconds.\n\n## Billing\n\nPay by card.", encoding="utf-8")
    document = load_document(path)
    chunks = split_loaded_document(document, chunk_size=40, chunk_overlap=5)
    assert document.filename == "guide.txt"
    assert document.document_id
    assert chunks
    assert all(chunk.metadata["filename"] == "guide.txt" for chunk in chunks)


def test_empty_txt_document(tmp_path):
    path = tmp_path / "empty.txt"
    path.write_text("   ", encoding="utf-8")
    with pytest.raises(ValueError, match="no readable text"):
        load_document(path)
