from answerbot.retriever import RetrievedChunk, Retriever


class FakeDocStore:
    _dict = {"a": object(), "b": object()}


class FakeVectorStore:
    docstore = FakeDocStore()

    def similarity_search_with_score(self, query, k):
        class Document:
            page_content = "Reset the router and wait 30 seconds."
            metadata = {
                "filename": "router.pdf",
                "page": 2,
                "document_id": "doc1",
            }
        return [(Document(), 0.12)]


def test_retriever_returns_citations():
    result = Retriever(FakeVectorStore(), top_k=1).retrieve("How do I reset it?")
    assert len(result) == 1
    assert result[0].filename == "router.pdf"
    assert result[0].page == 2
    assert result[0].text
