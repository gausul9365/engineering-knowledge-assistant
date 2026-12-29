
import numpy as np

from app.rag.embeddings import EmbeddingModel


def main():
    print("Loading embedding model...")

    embedding_model = EmbeddingModel()

    print("Model loaded successfully.")

    print(
        "Embedding dimension:",
        embedding_model.get_dimension()
    )

    documents = [
        "JWT authentication protects application endpoints.",
        "FastAPI supports asynchronous API development.",
        "ChromaDB stores and retrieves vector embeddings."
    ]

    print("\nGenerating document embeddings...")

    document_vectors = embedding_model.embed_documents(
        documents
    )

    print("Document embedding shape:", document_vectors.shape)

    query = "How do we secure application APIs?"

    print("\nGenerating query embedding...")

    query_vector = embedding_model.embed_query(query)

    print("Query embedding shape:", query_vector.shape)

    # Calculate cosine similarity.
    # Our vectors are already L2-normalized.
    similarities = document_vectors @ query_vector

    print("\n========== SIMILARITY RESULTS ==========")

    ranked_results = sorted(
        zip(documents, similarities),
        key=lambda item: item[1],
        reverse=True
    )

    for text, score in ranked_results:
        print(f"\nSimilarity: {score:.4f}")
        print("Document:", text)

    # Verify normalization.
    norms = np.linalg.norm(document_vectors, axis=1)

    print("\nVector norms:", norms)


if __name__ == "__main__":
    main()
