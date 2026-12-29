from app.rag.embeddings import EmbeddingModel
from app.rag.vector_store import ChromaVectorStore


def main():

    embedding_model = EmbeddingModel()

    vector_store = ChromaVectorStore(
        persist_directory="storage/chroma",
        collection_name="engineering_knowledge",
        embedding_model=embedding_model
    )

    print("Stored chunks:", vector_store.count())


if __name__ == "__main__":
    main()