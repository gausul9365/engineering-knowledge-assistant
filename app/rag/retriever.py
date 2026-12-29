
from dataclasses import dataclass
from typing import Any

from app.rag.vector_store import (
    ChromaVectorStore,
    SearchResult,
)


@dataclass
class RetrievalConfig:
    top_k: int = 5
    min_similarity: float | None = None


class Retriever:

    def __init__(
        self,
        vector_store: ChromaVectorStore,
        config: RetrievalConfig | None = None,
    ):
        self.vector_store = vector_store
        self.config = config or RetrievalConfig()

        self._validate_config()

    def _validate_config(self):
        if self.config.top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        if (
            self.config.min_similarity is not None
            and not -1.0 <= self.config.min_similarity <= 1.0
        ):
            raise ValueError(
                "min_similarity must be between -1 and 1."
            )

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        where: dict[str, Any] | None = None,
        min_similarity: float | None = None,
    ) -> list[SearchResult]:

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty.")

        selected_top_k = (
            top_k if top_k is not None
            else self.config.top_k
        )

        selected_threshold = (
            min_similarity
            if min_similarity is not None
            else self.config.min_similarity
        )

        if selected_top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        if (
            selected_threshold is not None
            and not -1.0 <= selected_threshold <= 1.0
        ):
            raise ValueError(
                "min_similarity must be between -1 and 1."
            )

        results = self.vector_store.similarity_search(
            query=query,
            top_k=selected_top_k,
            where=where,
        )

        if selected_threshold is not None:
            results = [
                result
                for result in results
                if result.similarity >= selected_threshold
            ]

        return results
