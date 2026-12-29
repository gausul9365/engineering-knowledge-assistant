#  class will handle:
# - Persistent Chroma connection.
# - Collection creation.
# - Storing chunk text, vectors and metadata.
# - Semantic search.
# - Metadata filtering.
# - Returning similarity information.



# When we call:
# vector_store.add_documents(chunks)

# The internal sequence is:
# 1. Extract chunk IDs, text and metadata.
# 2. Send all chunk texts to the embedding model.
# 3. Receive an \(N \times 384\) embedding matrix.
# 4. Convert vectors to ordinary Python lists.
# 5. Upsert IDs, vectors, text and metadata into ChromaDB.
# 6. Persist the records in the configured database directory.


# when we call:
# vector_store.similarity_search(
#     "How does JWT authentication work?",
#     top_k=5
# )

# The sequence reverses:
# 1. Convert the query into a 384-dimensional vector.
# 2. Send that vector to Chroma.
# 3. Chroma finds the closest stored vectors.
# 4. Return text, metadata and distance.
# 5. Our wrapper converts distance into cosine similarity.
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb
import numpy as np

from app.ingestion.schemas import Document
from app.rag.embeddings import EmbeddingModel


@dataclass
class SearchResult:
    """One result returned by vector similarity search."""

    content: str
    metadata: dict[str, Any]
    distance: float
    similarity: float


class ChromaVectorStore:
    """
    Persistent vector storage using ChromaDB.

    Responsibilities:
    - Store document chunks and embeddings.
    - Search using query embeddings.
    - Preserve source metadata.
    """

    def __init__(
        self,
        persist_directory: str = "storage/chroma",
        collection_name: str = "engineering_knowledge",
        embedding_model: EmbeddingModel | None = None
    ):
        self.persist_directory = str(Path(persist_directory))

        Path(self.persist_directory).mkdir(
            parents=True,
            exist_ok=True
        )

        self.embedding_model = (
            embedding_model or EmbeddingModel()
        )

        self.dimension = self.embedding_model.get_dimension()

        self.client = chromadb.PersistentClient(
            path=self.persist_directory
        )

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={
                "hnsw:space": "cosine"
            }
        )

    @staticmethod
    def _sanitize_metadata(
        metadata: dict[str, Any]
    ) -> dict[str, str | int | float | bool]:
        """
        Convert metadata into Chroma-supported scalar values.

        Lists and dictionaries are serialized as JSON strings.
        None values are omitted.
        """

        sanitized = {}

        for key, value in metadata.items():

            if value is None:
                continue

            if isinstance(value, (str, int, float, bool)):
                sanitized[key] = value

            elif isinstance(value, (list, dict)):
                sanitized[key] = json.dumps(
                    value,
                    ensure_ascii=False
                )

            else:
                sanitized[key] = str(value)

        return sanitized

    def add_documents(
        self,
        documents: list[Document]
    ) -> int:
        """
        Generate embeddings and upsert document chunks.

        Returns the number of submitted documents.
        """

        if not documents:
            return 0

        ids = []
        texts = []
        metadatas = []

        for document in documents:

            chunk_id = document.metadata.get("chunk_id")

            if not chunk_id:
                raise ValueError(
                    "Every chunk must contain a chunk_id."
                )

            ids.append(str(chunk_id))
            texts.append(document.content)

            metadatas.append(
                self._sanitize_metadata(document.metadata)
            )

        if len(set(ids)) != len(ids):
            raise ValueError(
                "Duplicate chunk IDs found in the input batch."
            )

        embeddings = self.embedding_model.embed_documents(
            texts
        )

        if embeddings.shape != (
            len(documents),
            self.dimension
        ):
            raise ValueError(
                "Embedding count or dimension mismatch."
            )

        self.collection.upsert(
            ids=ids,
            embeddings=embeddings.tolist(),
            documents=texts,
            metadatas=metadatas
        )

        return len(documents)

    def similarity_search(
        self,
        query: str,
        top_k: int = 5,
        where: dict | None = None
    ) -> list[SearchResult]:
        """
        Search for relevant document chunks.

        Optional `where` applies Chroma metadata filtering.
        """

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        if self.collection.count() == 0:
            return []

        query_embedding = self.embedding_model.embed_query(
            query
        )

        query_arguments = {
            "query_embeddings": [
                query_embedding.tolist()
            ],
            "n_results": min(
                top_k,
                self.collection.count()
            ),
            "include": [
                "documents",
                "metadatas",
                "distances"
            ]
        }

        if where is not None:
            query_arguments["where"] = where

        results = self.collection.query(**query_arguments)

        search_results = []

        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]

        for content, metadata, distance in zip(
            documents,
            metadatas,
            distances
        ):
            distance = float(distance)

            # Chroma cosine distance = 1 - cosine similarity.
            similarity = 1.0 - distance

            search_results.append(
                SearchResult(
                    content=content,
                    metadata=metadata,
                    distance=distance,
                    similarity=similarity
                )
            )

        return search_results

    def count(self) -> int:
        """Return the total number of stored chunks."""

        return self.collection.count()
