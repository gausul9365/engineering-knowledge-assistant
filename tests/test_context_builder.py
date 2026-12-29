
import pytest

from app.rag.context_builder import ContextBuilder
from app.rag.reranker import RerankedResult
from app.rag.vector_store import SearchResult


def make_result(content, metadata=None, similarity=0.8, rerank_score=2.5):
    search_result = SearchResult(
        content=content,
        metadata=metadata or {},
        distance=1 - similarity,
        similarity=similarity,
    )

    return RerankedResult(
        result=search_result,
        rerank_score=rerank_score,
    )


def test_empty_results():
    builder = ContextBuilder()

    context = builder.build([])

    assert context.context_text == ""
    assert context.sources == []
    assert context.char_count == 0


def test_builds_context_with_source_information():
    results = [
        make_result(
            "RAG uses external documents.",
            {
                "source": "sample.pdf",
                "page": 2,
                "chunk_index": 0,
                "chunk_id": "chunk_001",
            },
        )
    ]

    context = ContextBuilder().build(results)

    assert "[S1]" in context.context_text
    assert "sample.pdf" in context.context_text
    assert "Page: 2" in context.context_text
    assert "RAG uses external documents." in context.context_text

    assert context.sources[0].source_id == "S1"
    assert context.sources[0].chunk_id == "chunk_001"


def test_missing_metadata_uses_fallback_values():
    results = [make_result("Some document content.")]

    context = ContextBuilder().build(results)

    assert "Unknown source" in context.context_text
    assert "Page: N/A" in context.context_text


def test_removes_exact_duplicates_after_whitespace_normalization():
    results = [
        make_result("RAG retrieves relevant information."),
        make_result("RAG   retrieves relevant information."),
    ]

    context = ContextBuilder().build(results)

    assert len(context.sources) == 1
    assert context.skipped_duplicates == 1


def test_preserves_reranked_order():
    results = [
        make_result(
            "First result",
            {"source": "first.pdf"},
            rerank_score=5.0,
        ),
        make_result(
            "Second result",
            {"source": "second.pdf"},
            rerank_score=2.0,
        ),
    ]

    context = ContextBuilder().build(results)

    assert context.sources[0].source == "first.pdf"
    assert context.sources[1].source == "second.pdf"

    assert context.context_text.index("first.pdf") < (
        context.context_text.index("second.pdf")
    )


def test_respects_character_budget():
    results = [
        make_result("First useful chunk."),
        make_result("Second useful chunk."),
    ]

    # Determine the size needed for the first chunk.
    first_context = ContextBuilder().build(results[:1])

    builder = ContextBuilder(max_chars=first_context.char_count)
    context = builder.build(results)

    assert context.char_count <= builder.max_chars
    assert len(context.sources) == 1
    assert context.skipped_for_budget == 1


def test_invalid_max_chars():
    with pytest.raises(ValueError):
        ContextBuilder(max_chars=0)

    with pytest.raises(TypeError):
        ContextBuilder(max_chars=1.5)
