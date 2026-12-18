"""Chat history helpers."""
from __future__ import annotations


def add_message(history: list[dict], role: str, content: str, sources: list[dict] | None = None) -> None:
    history.append({"role": role, "content": content, "sources": sources or []})


def clear_history(history: list[dict]) -> None:
    history.clear()
