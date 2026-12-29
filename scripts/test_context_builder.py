
from app.rag.embeddings import EmbeddingModel
from app.rag.vector_store import ChromaVectorStore
from app.rag.retriever import Retriever, RetrievalConfig
from app.rag.reranker import Reranker
from app.rag.context_builder import ContextBuilder


def main():
    query = "How does RAG retrieve relevant information?"

    # Step 1: Retrieve candidate chunks.
    embedding_model = EmbeddingModel()

    vector_store = ChromaVectorStore(
        embedding_model=embedding_model,
        collection_name="engineering_knowledge_v2",
    )

    retriever = Retriever(
        vector_store=vector_store,
        config=RetrievalConfig(top_k=6),
    )

    results = retriever.retrieve(query)

    print(f"\nRetrieved chunks: {len(results)}")

    # Step 2: Rerank candidates.
    reranker = Reranker()

    reranked_results = reranker.rerank(
        query=query,
        results=results,
        top_n=3,
    )

    print(f"Reranked chunks: {len(reranked_results)}")

    # Step 3: Construct context.
    context_builder = ContextBuilder(max_chars=6000)

    built_context = context_builder.build(reranked_results)

    print("\n" + "=" * 60)
    print("FINAL CONSTRUCTED CONTEXT")
    print("=" * 60)

    print(built_context.context_text)

    print("\n" + "=" * 60)
    print("CONTEXT STATISTICS")
    print("=" * 60)

    print(f"Characters: {built_context.char_count}")
    print(f"Sources: {len(built_context.sources)}")
    print(f"Duplicates skipped: {built_context.skipped_duplicates}")
    print(f"Chunks skipped for budget: {built_context.skipped_for_budget}")


if __name__ == "__main__":
    main()
