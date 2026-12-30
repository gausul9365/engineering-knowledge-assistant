import numpy as np
from sentence_transformers import SentenceTransformer


DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class EmbeddingModel:
    """
    Generate semantic embeddings for documents and queries.

    Uses the same model for both indexing and query-time embedding.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        model=None
    ):
        self.model_name = model_name

        # Optional model injection makes unit testing easier.
        self.model = model or SentenceTransformer(model_name)

        self.dimension = (
            self.model.get_sentence_embedding_dimension()
        )

    def embed_documents(
        self,
        texts: list[str]
    ) -> np.ndarray:
        """
        Convert multiple document chunks into embeddings.
        """

        if not texts:
            return np.empty(
                (0, self.dimension),
                dtype=np.float32
            )

        if not all(
            isinstance(text, str) and text.strip()
            for text in texts
        ):
            raise ValueError(
                "All document texts must be non-empty strings."
            )

        embeddings = self.model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False
        )

        return np.asarray(
            embeddings,
            dtype=np.float32
        )

    def embed_query(self, query: str) -> np.ndarray:
        """
        Convert one user query into an embedding vector.
        """

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty.")

        embedding = self.model.encode(
            query,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False
        )

        return np.asarray(
            embedding,
            dtype=np.float32
        )

    def get_dimension(self) -> int:
        """Return the embedding vector dimension."""

        return self.dimension
