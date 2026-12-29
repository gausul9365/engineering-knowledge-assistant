
import numpy as np
import pytest

from app.ingestion.schemas import Document
from app.rag.vector_store import ChromaVectorStore


class FakeEmbeddingModel:

    def get_dimension(self):
        return 3

    def embed_documents(self, texts):
        vectors = []

        for text in texts:
            if "JWT" in text or "authentication" in text:
                vectors.append([1.0, 0.0, 0.0])

            elif "Chroma" in text:
                vectors.append([0.0, 1.0, 0.0])

            else:
                vectors.append([0.0, 0.0, 1.0])

        return np.array(vectors, dtype=np.float32)

    def embed_query(self, query):
        if "JWT" in query or "authentication" in query:
            return np.array([1.0, 0.0, 0.0], dtype=np.float32)

        if "Chroma" in query:
            return np.array([0.0, 1.0, 0.0], dtype=np.float32)

        return np.array([0.0, 0.0, 1.0], dtype=np.float32)


@pytest.fixture
def vector_store(tmp_path):
    return ChromaVectorStore(
        persist_directory=str(tmp_path / "chroma"),
        collection_name="test_collection",
        embedding_model=FakeEmbeddingModel()
    )


def create_documents():
    return [
        Document(
            content="JWT authentication validates access tokens.",
            metadata={
                "chunk_id": "chunk_1",
                "source": "security.pdf",
                "page": 1
            }
        ),
        Document(
            content="Chroma stores vector embeddings.",
            metadata={
                "chunk_id": "chunk_2",
                "source": "database.pdf",
                "page": 2
            }
        ),
        Document(
            content="FastAPI supports API development.",
            metadata={
                "chunk_id": "chunk_3",
                "source": "fastapi.txt"
            }
        )
    ]


def test_add_documents(vector_store):
    documents = create_documents()

    inserted = vector_store.add_documents(documents)

    assert inserted == 3
    assert vector_store.count() == 3


def test_similarity_search(vector_store):
    vector_store.add_documents(create_documents())

    results = vector_store.similarity_search(
        "How does JWT authentication work?",
        top_k=2
    )

    assert len(results) == 2
    assert "JWT" in results[0].content
    assert results[0].similarity == pytest.approx(1.0)


def test_metadata_filtering(vector_store):
    vector_store.add_documents(create_documents())

    results = vector_store.similarity_search(
        "JWT authentication",
        top_k=5,
        where={"source": "security.pdf"}
    )

    assert len(results) == 1
    assert results[0].metadata["source"] == "security.pdf"


def test_empty_document_list(vector_store):
    assert vector_store.add_documents([]) == 0
    assert vector_store.count() == 0


def test_search_empty_collection(vector_store):
    results = vector_store.similarity_search(
        "JWT authentication"
    )

    assert results == []


def test_reject_missing_chunk_id(vector_store):
    documents = [
        Document(
            content="Some text",
            metadata={"source": "test.txt"}
        )
    ]

    with pytest.raises(ValueError):
        vector_store.add_documents(documents)


def test_reject_duplicate_ids(vector_store):
    documents = [
        Document(
            content="First text",
            metadata={"chunk_id": "same_id"}
        ),
        Document(
            content="Second text",
            metadata={"chunk_id": "same_id"}
        )
    ]

    with pytest.raises(ValueError):
        vector_store.add_documents(documents)


def test_reject_invalid_top_k(vector_store):
    with pytest.raises(ValueError):
        vector_store.similarity_search(
            "JWT authentication",
            top_k=0
        )


def test_upsert_does_not_duplicate_records(vector_store):
    documents = create_documents()

    vector_store.add_documents(documents)
    vector_store.add_documents(documents)

    assert vector_store.count() == 3
