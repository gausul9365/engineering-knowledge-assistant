
import pytest

from app.ingestion.schemas import Document
from app.ingestion.preprocess import (
    clean_text,
    preprocess_document,
    get_content_hash,
    deduplicate_documents,
)


def test_clean_text():
    text = "  FastAPI     is great.  \n\n\n RAG is useful.  "

    result = clean_text(text)

    assert result == "FastAPI is great.\n\nRAG is useful."


def test_clean_text_preserves_technical_symbols():
    text = "C++ != C#\nuser_id = v1.2.0"

    result = clean_text(text)

    assert "C++" in result
    assert "!=" in result
    assert "C#" in result
    assert "user_id" in result
    assert "v1.2.0" in result


def test_unicode_normalization():
    text = "ＡＢＣ"

    result = clean_text(text)

    assert result == "ABC"


def test_preprocess_preserves_metadata():
    document = Document(
        content="  FastAPI   is useful.  ",
        metadata={
            "source": "guide.pdf",
            "page": 2
        }
    )

    result = preprocess_document(document)

    assert result.content == "FastAPI is useful."
    assert result.metadata["source"] == "guide.pdf"
    assert result.metadata["page"] == 2


def test_content_hash():
    hash1 = get_content_hash("FastAPI   is useful.")
    hash2 = get_content_hash("FastAPI is useful.")

    assert hash1 == hash2


def test_deduplicate_documents():
    documents = [
        Document(
            content="FastAPI is useful.",
            metadata={"source": "a.txt"}
        ),
        Document(
            content="FastAPI   is useful.",
            metadata={"source": "b.txt"}
        ),
        Document(
            content="Chroma is a vector database.",
            metadata={"source": "c.txt"}
        )
    ]

    result = deduplicate_documents(documents)

    assert len(result) == 2

    assert result[0].metadata["source"] == "a.txt"

    assert result[0].metadata["duplicate_sources"][0]["source"] == "b.txt"


def test_clean_text_rejects_invalid_input():
    with pytest.raises(TypeError):
        clean_text(123)
