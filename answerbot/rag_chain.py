"""LangChain RAG orchestration."""
from __future__ import annotations

from dataclasses import dataclass, field

from langchain_core.messages import HumanMessage, SystemMessage

from .llm import create_chat_model, friendly_llm_error
from .prompts import SYSTEM_PROMPT, build_user_prompt


NO_INFORMATION = "I couldn't find that information in the uploaded documents."


@dataclass
class RAGResult:
    answer: str
    sources: list[dict] = field(default_factory=list)
    retrieved_chunks: list[dict] = field(default_factory=list)
    supported: bool = False


class RAGChain:
    def __init__(self, retriever, api_key: str, model: str, temperature: float = 0.1, max_tokens: int = 700):
        self.retriever = retriever
        self.chat_model = create_chat_model(api_key, model, temperature, max_tokens)

    def invoke(self, question: str) -> RAGResult:
        if not question.strip():
            raise ValueError("Enter a question before submitting.")
        chunks = self.retriever.retrieve(question)
        if not chunks:
            return RAGResult(answer=NO_INFORMATION)

        context_parts = []
        for chunk in chunks:
            page = f", page {chunk.page}" if chunk.page is not None else ""
            context_parts.append(f"[Source: {chunk.filename}{page}]\n{chunk.text}")
        context = "\n\n".join(context_parts)
        try:
            response = self.chat_model.invoke([
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=build_user_prompt(question, context)),
            ])
        except Exception as exc:
            raise RuntimeError(friendly_llm_error(exc)) from exc

        answer = response.content if hasattr(response, "content") else str(response)
        answer = answer.strip()
        supported = bool(answer) and NO_INFORMATION not in answer
        sources = []
        seen = set()
        for chunk in chunks:
            key = (chunk.filename, chunk.page)
            if key not in seen:
                seen.add(key)
                sources.append({
                    "filename": chunk.filename,
                    "page": chunk.page,
                    "text": chunk.text,
                    "document_id": chunk.document_id,
                })
        retrieved = [
            {"filename": c.filename, "page": c.page, "text": c.text, "score": c.score}
            for c in chunks
        ]
        return RAGResult(answer=answer or NO_INFORMATION, sources=sources, retrieved_chunks=retrieved, supported=supported)
