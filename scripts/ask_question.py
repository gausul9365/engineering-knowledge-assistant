
from app.rag.embeddings import EmbeddingModel
from app.rag.vector_store import ChromaVectorStore
from app.rag.retriever import Retriever, RetrievalConfig
from app.rag.reranker import Reranker
from app.rag.context_builder import ContextBuilder
from app.rag.answer_generator import AnswerGenerator


def main():
    query = input("\nAsk your engineering knowledge assistant: ").strip()

    if not query:
        print("Please enter a question.")
        return

    # 1. Load embedding model.
    embedding_model = EmbeddingModel()

    # 2. Connect to the existing Chroma collection.
    vector_store = ChromaVectorStore(
        embedding_model=embedding_model,
        collection_name="engineering_knowledge_v2",
    )

    # 3. Retrieve candidate chunks.
    retriever = Retriever(
        vector_store=vector_store,
        config=RetrievalConfig(top_k=6),
    )

    retrieved_results = retriever.retrieve(query)

    print(f"\nRetrieved candidates: {len(retrieved_results)}")

    if not retrieved_results:
        print("No relevant documents were retrieved.")
        return

    # 4. Rerank candidates.
    reranker = Reranker()

    reranked_results = reranker.rerank(
        query=query,
        results=retrieved_results,
        top_n=3,
    )

    print(f"Reranked candidates: {len(reranked_results)}")

    # 5. Construct context.
    context_builder = ContextBuilder(max_chars=6000)

    built_context = context_builder.build(reranked_results)

    print(f"Context sources: {len(built_context.sources)}")
    print(f"Context characters: {built_context.char_count}")
    print(f"Duplicates skipped: {built_context.skipped_duplicates}")
    print(f"Budget skips: {built_context.skipped_for_budget}")

    # 6. Generate grounded answer.
    answer_generator = AnswerGenerator()

    answer_result = answer_generator.generate(
        query=query,
        built_context=built_context,
    )

    # 7. Display answer.
    print("\n" + "=" * 65)
    print("ASSISTANT ANSWER")
    print("=" * 65)

    print(answer_result.answer)

    # 8. Display validated source references.
    print("\n" + "=" * 65)
    print("CITED SOURCES")
    print("=" * 65)

    if answer_result.sources:
        for source in answer_result.sources:
            print(f"\n[{source.source_id}]")
            print(f"File: {source.source}")
            print(f"Page: {source.page or 'N/A'}")
            print(f"Chunk index: {source.chunk_index}")
            print(f"Chunk ID: {source.chunk_id}")
    else:
        print("No valid source citations were returned.")

    if answer_result.invalid_source_ids:
        print(
            "\nWARNING: Invalid citation IDs:",
            answer_result.invalid_source_ids,
        )

    if answer_result.insufficient_evidence:
        print("\nEvidence status: INSUFFICIENT")


if __name__ == "__main__":
    main()
