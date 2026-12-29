
from app.rag.embeddings import EmbeddingModel
from app.rag.vector_store import ChromaVectorStore


def main():
    print("Initializing embedding model...")

    embedding_model = EmbeddingModel()

    store = ChromaVectorStore(
        persist_directory="storage/chroma",
        collection_name="engineering_knowledge_v2",
        embedding_model=embedding_model,
    )

    print(f"\nIndexed chunks: {store.count()}")
    print("\nSemantic Search is ready!")
    print("Type 'exit' to quit.")

    while True:
        query = input("\nEnter your question: ").strip()

        if query.lower() in {"exit", "quit"}:
            print("Exiting semantic search.")
            break

        if not query:
            print("Please enter a valid question.")
            continue

        results = store.similarity_search(query, top_k=5)

        if not results:
            print("No matching documents found.")
            continue

        print(f"\nRetrieved {len(results)} chunks")

        for rank, result in enumerate(results, start=1):
            print("\n" + "=" * 70)
            print(f"Rank: {rank}")
            print(f"Similarity: {result.similarity:.4f}")
            print(f"Cosine Distance: {result.distance:.4f}")

            metadata = result.metadata

            print(f"Source: {metadata.get('source', 'Unknown')}")
            print(f"Page: {metadata.get('page', 'N/A')}")
            print(f"Chunk Index: {metadata.get('chunk_index', 'N/A')}")

            print("\nContent:")
            print(result.content)

        print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
