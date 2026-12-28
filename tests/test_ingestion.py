import pytest

from app.ingestion.schemas import Document


def test_document_creation():
    document = Document(
        content="FastAPI is a Python web framework.",
        metadata={"source": "notes.txt"}
    )

    assert document.content.startswith("FastAPI")
    assert document.metadata["source"] == "notes.txt"


def test_document_rejects_empty_content():
    with pytest.raises(ValueError):
        Document(content="   ")


def test_document_rejects_invalid_content():
    with pytest.raises(TypeError):
        Document(content=123)


def test_document_default_metadata():
    document = Document(content="Valid document")

    assert document.metadata == {}
