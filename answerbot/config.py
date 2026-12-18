"""Configuration, read from environment variables / the .env file."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DEFAULT_MODELS = (
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
)
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def _bool(name: str, default: bool) -> bool:
    v = os.getenv(name)
    if v is None or v.strip() == "":
        return default
    return v.strip().lower() in {"1", "true", "yes", "on"}


def _num(name: str, default, cast):
    v = os.getenv(name)
    if v is None or v.strip() == "":
        return default
    try:
        return cast(v)
    except ValueError:
        raise SystemExit(f"Invalid value for {name} in .env: {v!r}")


@dataclass
class Config:
    provider: str = "groq"
    model: str = "llama-3.3-70b-versatile"
    api_key: str = ""
    top_k: int = 5
    temperature: float = 0.1
    max_tokens: int = 700
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    index_dir: str = str(ROOT / "data" / "faiss_index")
    uploads_dir: str = str(ROOT / "data" / "uploads")
    registry_path: str = str(ROOT / "data" / "document_registry.json")
    chunk_size: int = 1000
    chunk_overlap: int = 150
    available_models: tuple[str, ...] = field(default_factory=lambda: DEFAULT_MODELS)
    min_coverage: float = 0.12
    stale_days: int = 540
    workers: int = 4
    verify: bool = True
    max_article_chars: int = 6000

    @classmethod
    def from_env(cls) -> "Config":
        key = os.getenv("GROQ_API_KEY", "").strip()
        return cls(
            provider="groq",
            model=os.getenv("GROQ_MODEL", "").strip() or os.getenv("MODEL", "").strip() or DEFAULT_MODELS[0],
            api_key=key,
            top_k=_num("TOP_K", 5, int),
            temperature=_num("TEMPERATURE", 0.1, float),
            max_tokens=_num("MAX_OUTPUT_TOKENS", 700, int),
            embedding_model=os.getenv("EMBEDDING_MODEL", "").strip() or DEFAULT_EMBEDDING_MODEL,
            min_coverage=_num("MIN_COVERAGE", 0.12, float),
            stale_days=_num("STALE_DAYS", 540, int),
            workers=_num("WORKERS", 4, int),
            verify=_bool("VERIFY", True),
        )
