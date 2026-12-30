
from app.ingestion.service import ingest_directory as load_directory
from app.rag.chunking import recursive_chunking
from app.rag.embeddings import EmbeddingModel
from app.rag.vector_store import ChromaVectorStore
from app.rag.retriever import Retriever, RetrievalConfig
from app.rag.reranker import Reranker
from app.rag.context_builder import ContextBuilder
from app.rag.answer_generator import AnswerGenerator


class RAGService:

    def __init__(
        self,
        embedding_model_name="sentence-transformers/all-MiniLM-L6-v2",
        collection_name="engineering_knowledge",
        persist_directory="storage/chroma",
        chunk_size=500,
        overlap=100,
        top_k=5,
        max_context_chars=6000,
    ):

        self.chunk_size = chunk_size
        self.overlap = overlap

        # Initialize embedding model
        self.embedding_model = EmbeddingModel(
            model_name=embedding_model_name
        )

        # Initialize vector database
        self.vector_store = ChromaVectorStore(
            persist_directory=persist_directory,
            collection_name=collection_name,
            embedding_model=self.embedding_model,
        )

        # Initialize retriever
        self.retriever = Retriever(
            vector_store=self.vector_store,
            config=RetrievalConfig(top_k=top_k),
        )

        # Initialize reranker
        self.reranker = Reranker()

        # Initialize context builder
        self.context_builder = ContextBuilder(
            max_chars=max_context_chars
        )

        # Initialize answer generator
        self.answer_generator = AnswerGenerator()

    def ingest_directory(self, directory_path: str):
        """
        Load, chunk, embed and store documents.
        """

        # Load and preprocess documents
        ingestion_result = load_directory(directory_path)

        all_chunks = []

        # Split documents into chunks
        for document in ingestion_result.documents:

            chunks = recursive_chunking(
                document=document,
                chunk_size=self.chunk_size,
                overlap=self.overlap,
            )

            all_chunks.extend(chunks)

        # Generate embeddings and store chunks
        indexed_count = self.vector_store.add_documents(
            all_chunks
        )

        return {
            "total_files": ingestion_result.total_files,
            "processed_files": len(ingestion_result.processed_files),
            "failed_files": ingestion_result.failed_files,
            "duplicate_documents": ingestion_result.duplicate_documents,
            "total_chunks": len(all_chunks),
            "indexed_chunks": indexed_count,
        }

    def ask(self, query: str):
        """
        Retrieve relevant context and generate an answer.
        """

        # Retrieve relevant chunks
        retrieved_results = self.retriever.retrieve(query)

        # Rerank retrieved chunks
        reranked_results = self.reranker.rerank(
            query=query,
            results=retrieved_results,
            top_n=self.retriever.config.top_k,
        )

        # Build context from reranked chunks
        built_context = self.context_builder.build(
            reranked_results
        )

        # Generate grounded answer
        answer = self.answer_generator.generate(
          query=query,
          built_context=built_context,
        )

        return answer
