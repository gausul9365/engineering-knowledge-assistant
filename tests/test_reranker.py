
import pytest

from app.rag.reranker import Reranker
from app.rag.vector_store import SearchResult


class FakeCrossEncoder:

    def predict(self, pairs):
        # Simulate relevance scores.
        return [0.2, 0.9, 0.5][:len(pairs)]


def create_results():

    return [
        SearchResult(
            content="General API information",
            metadata={"source": "api.pdf"},
            distance=0.2,
            similarity=0.8,
        ),
        SearchResult(
            content="JWT expiration and refresh token handling",
            metadata={"source": "security.pdf"},
            distance=0.3,
            similarity=0.7,
        ),
        SearchResult(
            content="Database connection pooling",
            metadata={"source": "database.pdf"},
            distance=0.4,
            similarity=0.6,
        ),
    ]


def test_reranker_sorts_by_score():

    reranker = Reranker(model=FakeCrossEncoder())

    results = reranker.rerank(
        "How does JWT expiration work?",
        create_results(),
    )

    assert results[0].rerank_score == 0.9
    assert results[1].rerank_score == 0.5
    assert results[2].rerank_score == 0.2


def test_reranker_returns_top_n():

    reranker = Reranker(model=FakeCrossEncoder())

    results = reranker.rerank(
        "JWT expiration",
        create_results(),
        top_n=2,
    )

    assert len(results) == 2


def test_empty_results():

    reranker = Reranker(model=FakeCrossEncoder())

    results = reranker.rerank("JWT expiration", [])

    assert results == []


def test_empty_query_rejected():

    reranker = Reranker(model=FakeCrossEncoder())

    with pytest.raises(ValueError):
        reranker.rerank("", create_results())


def test_invalid_top_n_rejected():

    reranker = Reranker(model=FakeCrossEncoder())

    with pytest.raises(ValueError):
        reranker.rerank(
            "JWT expiration",
            create_results(),
            top_n=0,
        )
