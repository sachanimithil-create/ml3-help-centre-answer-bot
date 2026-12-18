"""Retriever wrapper for FAISS similarity search."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RetrievedChunk:
    text: str
    filename: str
    page: int | None
    document_id: str
    score: float


class Retriever:
    def __init__(self, vector_store, top_k: int = 5):
        self.vector_store = vector_store
        self.top_k = top_k

    def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        if self.vector_store is None:
            return []
        k = min(top_k or self.top_k, len(self.vector_store.docstore._dict))
        if k <= 0:
            return []
        try:
            matches = self.vector_store.similarity_search_with_score(query, k=k)
        except Exception as exc:
            raise RuntimeError(f"Vector search failed: {exc}") from exc
        results = []
        for document, distance in matches:
            metadata = document.metadata or {}
            results.append(RetrievedChunk(
                text=document.page_content,
                filename=str(metadata.get("filename", "Unknown")),
                page=int(metadata["page"]) if metadata.get("page") is not None else None,
                document_id=str(metadata.get("document_id", "")),
                score=float(distance),
            ))
        return results
