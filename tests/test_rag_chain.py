from types import SimpleNamespace

import answerbot.rag_chain as rag_module
from answerbot.rag_chain import NO_INFORMATION, RAGChain
from answerbot.retriever import RetrievedChunk


class FakeRetriever:
    def __init__(self, chunks):
        self.chunks = chunks

    def retrieve(self, query):
        return self.chunks


class FakeModel:
    def invoke(self, messages):
        return SimpleNamespace(content="Restart the router and wait 30 seconds.")


def test_rag_chain_generates_answer_and_sources(monkeypatch):
    monkeypatch.setattr(rag_module, "create_chat_model", lambda *args, **kwargs: FakeModel())
    chain = RAGChain(
        FakeRetriever([RetrievedChunk("Restart and wait.", "router.pdf", 3, "doc1", 0.1)]),
        "test-key",
        "test-model",
    )
    result = chain.invoke("How do I restart?")
    assert "Restart" in result.answer
    assert result.sources[0]["filename"] == "router.pdf"
    assert result.sources[0]["page"] == 3


def test_rag_chain_refuses_when_retrieval_is_empty(monkeypatch):
    monkeypatch.setattr(rag_module, "create_chat_model", lambda *args, **kwargs: FakeModel())
    chain = RAGChain(FakeRetriever([]), "test-key", "test-model")
    result = chain.invoke("What is the moon made of?")
    assert result.answer == NO_INFORMATION
    assert not result.supported
