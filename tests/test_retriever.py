
import pytest

from app.rag.retriever import Retriever, RetrievalConfig
from app.rag.vector_store import SearchResult


class FakeVectorStore:

    def similarity_search(
        self,
        query,
        top_k=5,
        where=None,
    ):
        results = [
            SearchResult(
                content="JWT authentication information",
                metadata={"source": "security.pdf"},
                distance=0.10,
                similarity=0.90,
            ),
            SearchResult(
                content="Database connection information",
                metadata={"source": "database.pdf"},
                distance=0.40,
                similarity=0.60,
            ),
            SearchResult(
                content="General API information",
                metadata={"source": "api.pdf"},
                distance=0.80,
                similarity=0.20,
            ),
        ]

        if where:
            results = [
                result for result in results
                if all(
                    result.metadata.get(key) == value
                    for key, value in where.items()
                )
            ]

        return results[:top_k]


def test_default_top_k():
    retriever = Retriever(
        FakeVectorStore(),
        RetrievalConfig(top_k=2),
    )

    results = retriever.retrieve("JWT authentication")

    assert len(results) == 2


def test_custom_top_k():
    retriever = Retriever(FakeVectorStore())

    results = retriever.retrieve(
        "JWT authentication",
        top_k=1,
    )

    assert len(results) == 1


def test_metadata_filter():
    retriever = Retriever(FakeVectorStore())

    results = retriever.retrieve(
        "JWT authentication",
        where={"source": "security.pdf"},
    )

    assert len(results) == 1
    assert results[0].metadata["source"] == "security.pdf"


def test_similarity_threshold():
    retriever = Retriever(FakeVectorStore())

    results = retriever.retrieve(
        "JWT authentication",
        min_similarity=0.50,
    )

    assert len(results) == 2
    assert all(r.similarity >= 0.50 for r in results)


def test_empty_query_rejected():
    retriever = Retriever(FakeVectorStore())

    with pytest.raises(ValueError):
        retriever.retrieve("")


def test_invalid_top_k_rejected():
    retriever = Retriever(FakeVectorStore())

    with pytest.raises(ValueError):
        retriever.retrieve("JWT", top_k=0)


def test_invalid_threshold_rejected():
    retriever = Retriever(FakeVectorStore())

    with pytest.raises(ValueError):
        retriever.retrieve("JWT", min_similarity=1.5)


def test_no_results_above_threshold():
    retriever = Retriever(FakeVectorStore())

    results = retriever.retrieve(
        "Quantum computing",
        min_similarity=0.95,
    )

    assert results == []
