"""Document cleaning and chunk splitting."""
from __future__ import annotations

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_loaded_document(document, chunk_size: int = 1000, chunk_overlap: int = 150) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = []
    for page_number, page_text in document.pages.items():
        page_chunks = splitter.split_text(page_text)
        for index, chunk in enumerate(page_chunks, start=1):
            chunks.append(Document(
                page_content=chunk,
                metadata={
                    "document_id": document.document_id,
                    "filename": document.filename,
                    "page": page_number,
                    "chunk": index,
                    "sha256": document.sha256,
                },
            ))
    if not chunks:
        raise ValueError("No text chunks could be created from the document.")
    return chunks
