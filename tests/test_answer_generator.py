
import pytest

from app.rag.answer_generator import (
    AnswerGenerator,
    INSUFFICIENT_EVIDENCE_MESSAGE,
)
from app.rag.context_builder import ContextBuilder
from app.rag.reranker import RerankedResult
from app.rag.vector_store import SearchResult


class FakeResponse:
    def __init__(self, content):
        self.content = content


class FakeLLM:
    def __init__(self, response):
        self.response = response
        self.called = False

    def invoke(self, messages):
        self.called = True
        return FakeResponse(self.response)


def make_context():
    result = SearchResult(
        content="RAG retrieves relevant document chunks.",
        metadata={
            "source": "sample.pdf",
            "page": 2,
            "chunk_index": 0,
            "chunk_id": "chunk_001",
        },
        distance=0.2,
        similarity=0.8,
    )

    reranked = RerankedResult(
        result=result,
        rerank_score=4.5,
    )

    return ContextBuilder().build([reranked])


def test_generates_answer_with_valid_citation():
    fake_llm = FakeLLM(
        "RAG retrieves relevant document chunks [S1]."
    )

    generator = AnswerGenerator(model=fake_llm)
    result = generator.generate(
        "How does RAG retrieve information?",
        make_context(),
    )

    assert fake_llm.called
    assert "[S1]" in result.answer
    assert result.used_source_ids == ["S1"]
    assert len(result.sources) == 1
    assert result.invalid_source_ids == []


def test_detects_invalid_citation():
    fake_llm = FakeLLM(
        "RAG retrieves relevant information [S99]."
    )

    generator = AnswerGenerator(model=fake_llm)
    result = generator.generate(
        "How does RAG work?",
        make_context(),
    )

    assert result.invalid_source_ids == ["S99"]
    assert result.used_source_ids == []


def test_empty_context_does_not_call_llm():
    fake_llm = FakeLLM("This should never be returned.")

    generator = AnswerGenerator(model=fake_llm)
    empty_context = ContextBuilder().build([])

    result = generator.generate(
        "What is RAG?",
        empty_context,
    )

    assert not fake_llm.called
    assert result.insufficient_evidence
    assert result.answer == INSUFFICIENT_EVIDENCE_MESSAGE
    assert result.sources == []


def test_rejects_empty_query():
    generator = AnswerGenerator(
        model=FakeLLM("Some answer.")
    )

    with pytest.raises(ValueError):
        generator.generate("", make_context())


def test_rejects_empty_model_response():
    generator = AnswerGenerator(model=FakeLLM("   "))

    with pytest.raises(ValueError):
        generator.generate("What is RAG?", make_context())



def test_accepts_full_width_citation_brackets():
    fake_llm = FakeLLM(
        "RAG uses document retrieval 【S1】."
    )

    generator = AnswerGenerator(model=fake_llm)

    result = generator.generate(
        "How does RAG work?",
        make_context(),
    )

    assert result.used_source_ids == ["S1"]
    assert len(result.sources) == 1
    assert result.invalid_source_ids == []


def test_detects_mixed_citation_formats():
    fake_llm = FakeLLM(
        "RAG retrieves information [S1] and uses ChromaDB 【S99】."
    )

    generator = AnswerGenerator(model=fake_llm)

    result = generator.generate(
        "How does RAG work?",
        make_context(),
    )

    assert result.used_source_ids == ["S1"]
    assert result.invalid_source_ids == ["S99"]
    assert len(result.sources) == 1
