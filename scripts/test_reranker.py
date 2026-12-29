
from app.rag.embeddings import EmbeddingModel
from app.rag.vector_store import ChromaVectorStore
from app.rag.retriever import Retriever, RetrievalConfig
from app.rag.reranker import Reranker


def main():

    query = "How does RAG retrieve relevant information?"

    embedding_model = EmbeddingModel()

    store = ChromaVectorStore(
        persist_directory="storage/chroma",
        collection_name="engineering_knowledge_v2",
        embedding_model=embedding_model,
    )

    retriever = Retriever(
        vector_store=store,
        config=RetrievalConfig(top_k=6),
    )

    print("Retrieving candidate chunks...")

    candidates = retriever.retrieve(query)

    print(f"Initial candidates: {len(candidates)}")

    print("\nINITIAL RETRIEVAL")

    for rank, result in enumerate(candidates, 1):
        print(
            f"\nRank {rank} | "
            f"Similarity: {result.similarity:.4f}"
        )
        print(f"Source: {result.metadata.get('source')}")
        print(f"Content: {result.content[:200]}")

    print("\nLoading cross-encoder reranker...")

    reranker = Reranker()

    final_results = reranker.rerank(
        query=query,
        results=candidates,
        top_n=3,
    )

    print("\nRERANKED RESULTS")

    for rank, item in enumerate(final_results, 1):

        result = item.result

        print(
            f"\nRank {rank} | "
            f"Rerank score: {item.rerank_score:.4f}"
        )

        print(f"Original similarity: {result.similarity:.4f}")
        print(f"Source: {result.metadata.get('source')}")
        print(f"Page: {result.metadata.get('page')}")
        print(f"Content: {result.content[:250]}")


if __name__ == "__main__":
    main()
