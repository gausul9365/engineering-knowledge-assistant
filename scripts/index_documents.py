
from app.ingestion.service import ingest_directory

from app.rag.chunking import recursive_chunking
from app.rag.embeddings import EmbeddingModel
from app.rag.vector_store import ChromaVectorStore


def main():

    print("\n========== DOCUMENT INGESTION ==========")

    ingestion_result = ingest_directory(
        "data/documents"
    )

    print(
        "Documents extracted:",
        len(ingestion_result.documents)
    )

    print("\n========== CHUNKING ==========")

    all_chunks = []

    for document in ingestion_result.documents:

        chunks = recursive_chunking(
            document,
            chunk_size=500,
            overlap=100
        )

        all_chunks.extend(chunks)

        print(
            f"{document.metadata.get('source')} | "
            f"Chunks: {len(chunks)}"
        )

    print("\nTotal chunks:", len(all_chunks))

    print("\n========== EMBEDDING MODEL ==========")

    embedding_model = EmbeddingModel()

    print("Model:", embedding_model.model_name)
    print("Dimensions:", embedding_model.get_dimension())

    print("\n========== CHROMA INDEXING ==========")

    vector_store = ChromaVectorStore(
        persist_directory="storage/chroma",
        collection_name="engineering_knowledge_v2",
        embedding_model=embedding_model
    )

    indexed_count = vector_store.add_documents(
        all_chunks
    )

    print("Submitted chunks:", indexed_count)
    print("Stored chunks:", vector_store.count())

    print("\n========== INDEXING COMPLETED ==========")


if __name__ == "__main__":
    main()
