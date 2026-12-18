"""Hugging Face sentence-transformer embeddings."""
from __future__ import annotations

from functools import lru_cache


@lru_cache(maxsize=4)
def get_embeddings(model_name: str):
    try:
        from langchain_huggingface import HuggingFaceEmbeddings
    except ImportError as exc:
        raise RuntimeError("LangChain Hugging Face integration is not installed.") from exc
    try:
        return HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    except Exception as exc:
        raise RuntimeError(f"Failed to load embedding model '{model_name}': {exc}") from exc
