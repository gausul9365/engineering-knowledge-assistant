
from app.rag.embeddings import EmbeddingModel
from app.rag.vector_store import ChromaVectorStore
from app.rag.retriever import Retriever, RetrievalConfig


def main():

    model = EmbeddingModel()

    store = ChromaVectorStore(
        persist_directory="storage/chroma",
        collection_name="engineering_knowledge_v2",
        embedding_model=model,
    )

    retriever = Retriever(
        vector_store=store,
        config=RetrievalConfig(
            top_k=5,
            min_similarity=None,
        ),
    )

    query = "How does RAG retrieve relevant information?"

    experiments = [1, 3, 5, 10]

    for k in experiments:

        print("\n" + "=" * 60)
        print(f"TOP-K EXPERIMENT: {k}")

        results = retriever.retrieve(
            query=query,
            top_k=k,
        )

        for rank, result in enumerate(results, 1):

            print(f"\nRank: {rank}")
            print(f"Similarity: {result.similarity:.4f}")
            print(f"Source: {result.metadata.get('source')}")
            print(f"Page: {result.metadata.get('page')}")
            print(f"Content: {result.content[:250]}")


if __name__ == "__main__":
    main()
