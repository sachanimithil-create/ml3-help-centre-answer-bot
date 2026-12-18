"""Persistent FAISS vector database and document registry."""
from __future__ import annotations

import json
from pathlib import Path

from langchain_community.vectorstores import FAISS


class VectorStoreManager:
    def __init__(self, index_dir: str, registry_path: str, embeddings):
        self.index_dir = Path(index_dir)
        self.registry_path = Path(registry_path)
        self.embeddings = embeddings
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)

    def load_registry(self) -> dict:
        if not self.registry_path.exists():
            return {"documents": {}}
        try:
            data = json.loads(self.registry_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) and isinstance(data.get("documents"), dict) else {"documents": {}}
        except json.JSONDecodeError:
            return {"documents": {}}

    def save_registry(self, registry: dict) -> None:
        self.registry_path.write_text(json.dumps(registry, indent=2, ensure_ascii=False), encoding="utf-8")

    def is_duplicate(self, sha256: str) -> str | None:
        registry = self.load_registry()
        for document_id, info in registry["documents"].items():
            if info.get("sha256") == sha256:
                return document_id
        return None

    def load(self):
        index_file = self.index_dir / "index.faiss"
        if not index_file.exists():
            return None
        try:
            return FAISS.load_local(str(self.index_dir), self.embeddings, allow_dangerous_deserialization=True)
        except Exception:
            return None

    def add_documents(self, documents: list):
        existing = self.load()
        if existing is None:
            store = FAISS.from_documents(documents, self.embeddings)
        else:
            store = existing
            store.add_documents(documents)
        store.save_local(str(self.index_dir))
        return store

    def remove_document(self, document_id: str) -> bool:
        store = self.load()
        registry = self.load_registry()
        if document_id not in registry["documents"]:
            return False
        del registry["documents"][document_id]
        remaining = []
        if store is not None:
            remaining = [
                doc for doc in store.docstore._dict.values()
                if doc.metadata.get("document_id") != document_id
            ]
        if remaining:
            rebuilt = FAISS.from_documents(remaining, self.embeddings)
            rebuilt.save_local(str(self.index_dir))
        else:
            for path in self.index_dir.glob("*"):
                if path.is_file():
                    path.unlink()
        self.save_registry(registry)
        return True

    def register_document(self, document, chunk_count: int) -> None:
        registry = self.load_registry()
        registry["documents"][document.document_id] = {
            "filename": document.filename,
            "sha256": document.sha256,
            "size": document.file_size,
            "chunks": chunk_count,
        }
        self.save_registry(registry)
