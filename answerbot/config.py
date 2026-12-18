"""Configuration, read from environment variables / the .env file."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DEFAULT_MODELS = {"anthropic": "claude-sonnet-5-5", "openai": "gpt-4o"}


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
    provider: str = "anthropic"
    model: str = ""
    api_key: str = ""
    top_k: int = 5
    min_coverage: float = 0.12
    stale_days: int = 540
    workers: int = 4
    verify: bool = True
    max_article_chars: int = 6000

    @classmethod
    def from_env(cls) -> "Config":
        a_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
        o_key = os.getenv("OPENAI_API_KEY", "").strip()
        provider = os.getenv("PROVIDER", "").strip().lower()
        if not provider:
            provider = "anthropic" if a_key or not o_key else "openai"
        if provider not in DEFAULT_MODELS:
            raise SystemExit("PROVIDER must be 'anthropic' or 'openai'")
        key = a_key if provider == "anthropic" else o_key
        return cls(
            provider=provider,
            model=os.getenv("MODEL", "").strip() or DEFAULT_MODELS[provider],
            api_key=key,
            top_k=_num("TOP_K", 5, int),
            min_coverage=_num("MIN_COVERAGE", 0.12, float),
            stale_days=_num("STALE_DAYS", 540, int),
            workers=_num("WORKERS", 4, int),
            verify=_bool("VERIFY", True),
        )
