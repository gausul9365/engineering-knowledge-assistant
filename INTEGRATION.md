
# RAG Pipeline - Integration Guide

## 1. Overview

This project provides a reusable Retrieval-Augmented Generation (RAG) pipeline.

It supports:
- Document ingestion (PDF, TXT, DOCX)
- Text preprocessing and chunking
- Embedding generation
- ChromaDB vector storage
- Semantic retrieval
- Cross-encoder reranking
- Context construction
- LLM-based answer generation
- Source citations

The pipeline can be integrated into other Python applications.

## 2. Requirements

- Python 3.10+
- Dependencies listed in requirements.txt
- Groq API key

Install dependencies:

```bash
pip install -r requirements.txt
```

## 3. Environment Configuration

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=your_groq_api_key
LLM_MODEL=your_supported_groq_model
```

The current implementation uses Groq's OpenAI-compatible API endpoint.

## 4. Initialize RAGService

Import the service:

```python
from app.integration.rag_service import RAGService
```

Initialize it:

```python
rag = RAGService(
    embedding_model_name="sentence-transformers/all-MiniLM-L6-v2",
    collection_name="my_project_knowledge",
    persist_directory="storage/chroma",
    chunk_size=500,
    overlap=100,
    top_k=5,
    max_context_chars=6000
)
```

### Configuration

| Parameter | Purpose |
|---|---|
| embedding_model_name | Embedding model |
| collection_name | ChromaDB collection |
| persist_directory | Vector database location |
| chunk_size | Maximum chunk size |
| overlap | Chunk overlap |
| top_k | Number of retrieved results |
| max_context_chars | Context character limit |

## 5. Index Documents

Place supported documents inside a directory.

```python
result = rag.ingest_directory("data/documents")

print(result)
```

The method loads documents, creates chunks, generates embeddings and stores them in ChromaDB.

It returns indexing statistics, including processed files, failed files and indexed chunks.

## 6. Ask Questions

```python
response = rag.ask(
    "Explain Retrieval Augmented Generation."
)

print(response.answer)
```

## 7. Access Source Citations

```python
for source in response.sources:
    print("Source ID:", source.source_id)
    print("Filename:", source.source)
    print("Page:", source.page)
```

The answer also provides:
- used_source_ids
- invalid_source_ids
- insufficient_evidence

## 8. Reuse in Another Python Project

Make the RAG project available to the other application.

For example, install it as a local editable package after adding suitable Python packaging configuration:

```bash
pip install -e /path/to/engineering-knowledge-assistant
```

Then import it:

```python
from app.integration.rag_service import RAGService

rag = RAGService(
    collection_name="customer_support"
)

rag.ingest_directory("documents/")

response = rag.ask(
    "How can I reset my password?"
)

print(response.answer)
```

Ensure the new application has the required dependencies, environment variables and access to the document directory.

## 9. Important Notes

- Use a separate collection for each application's knowledge base.
- Keep API keys in environment variables.
- Use the same embedding model for indexing and querying.
- When changing embedding models, re-index the documents.
- ChromaDB storage must persist between application runs.
- The current implementation uses a default CrossEncoder reranker.
- The current service is designed for Python integration, not direct HTTP access.

## 10. Current Limitations

- Supports PDF, TXT and DOCX ingestion.
- Uses ChromaDB as the vector database.
- Uses a configured Groq-compatible LLM endpoint.
- Does not yet provide a FastAPI interface.
- Does not implement user-level document access control.
- Does not automatically remove obsolete chunks when source documents change.

