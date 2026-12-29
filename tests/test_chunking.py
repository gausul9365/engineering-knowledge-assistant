
import pytest

from app.ingestion.schemas import Document

from app.rag.chunking import (
    fixed_size_chunking,
    recursive_chunking,
    validate_chunk_parameters,
)


def create_sample_document():
    return Document(
        content=(
            "FastAPI is a Python framework. "
            "It supports asynchronous programming.\n\n"
            "RAG retrieves relevant documents. "
            "Embeddings represent text as vectors.\n\n"
            "Chroma stores and searches vectors."
        ),
        metadata={
            "source": "sample.txt",
            "file_type": "txt"
        }
    )


def test_fixed_size_chunking():
    document = Document(
        content="A" * 1200,
        metadata={"source": "sample.txt"}
    )

    chunks = fixed_size_chunking(
        document,
        chunk_size=500,
        overlap=100
    )

    assert len(chunks) == 3
    assert all(len(chunk.content) <= 500 for chunk in chunks)


def test_fixed_size_overlap():
    document = Document(
        content="A" * 1000,
        metadata={"source": "sample.txt"}
    )

    chunks = fixed_size_chunking(
        document,
        chunk_size=500,
        overlap=100
    )

    assert chunks[0].content[-100:] == chunks[1].content[:100]


def test_recursive_chunking():
    document = create_sample_document()

    chunks = recursive_chunking(
        document,
        chunk_size=100,
        overlap=20
    )

    assert len(chunks) > 1
    assert all(len(chunk.content) <= 100 for chunk in chunks)


def test_recursive_preserves_metadata():
    document = create_sample_document()

    chunks = recursive_chunking(
        document,
        chunk_size=100,
        overlap=20
    )

    assert chunks[0].metadata["source"] == "sample.txt"
    assert chunks[0].metadata["file_type"] == "txt"
    assert chunks[0].metadata["chunking_strategy"] == "recursive"


def test_chunk_ids_are_generated():
    document = create_sample_document()

    chunks = recursive_chunking(
        document,
        chunk_size=100,
        overlap=20
    )

    assert all(
        chunk.metadata["chunk_id"]
        for chunk in chunks
    )


def test_empty_document():
    document = Document(
        content="Valid text",
        metadata={"source": "empty.txt"}
    )

    document.content = ""

    assert fixed_size_chunking(document) == []
    assert recursive_chunking(document) == []


def test_invalid_chunk_size():
    with pytest.raises(ValueError):
        validate_chunk_parameters(0, 0)


def test_invalid_overlap():
    with pytest.raises(ValueError):
        validate_chunk_parameters(100, 100)


def test_negative_overlap():
    with pytest.raises(ValueError):
        validate_chunk_parameters(100, -1)
