
import numpy as np
import pytest

from app.rag.embeddings import EmbeddingModel


class FakeEmbeddingModel:
    """Fake model for isolated unit tests."""

    def get_sentence_embedding_dimension(self):
        return 384

    def encode(
        self,
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False
    ):
        if isinstance(texts, str):
            return np.ones(384, dtype=np.float32)

        return np.ones(
            (len(texts), 384),
            dtype=np.float32
        )


@pytest.fixture
def embedding_model():
    return EmbeddingModel(model=FakeEmbeddingModel())


def test_embedding_dimension(embedding_model):
    assert embedding_model.get_dimension() == 384


def test_embed_documents(embedding_model):
    texts = [
        "FastAPI is a Python framework.",
        "Chroma is a vector database."
    ]

    embeddings = embedding_model.embed_documents(texts)

    assert embeddings.shape == (2, 384)
    assert embeddings.dtype == np.float32


def test_embed_query(embedding_model):
    embedding = embedding_model.embed_query(
        "How does authentication work?"
    )

    assert embedding.shape == (384,)
    assert embedding.dtype == np.float32


def test_empty_document_list(embedding_model):
    embeddings = embedding_model.embed_documents([])

    assert embeddings.shape == (0, 384)


def test_reject_empty_query(embedding_model):
    with pytest.raises(ValueError):
        embedding_model.embed_query("")


def test_reject_invalid_document(embedding_model):
    with pytest.raises(ValueError):
        embedding_model.embed_documents([
            "Valid document",
            "   "
        ])
