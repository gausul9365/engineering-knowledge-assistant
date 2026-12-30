from app.integration.rag_service import RAGService


rag = RAGService(
    collection_name="rag_service_test",
    persist_directory="storage/chroma",
)

# Index documents
result = rag.ingest_directory("data")

print("\nINDEXING RESULT")
print(result)

# Ask a question
response = rag.ask(
    "What is Retrieval Augmented Generation?"
)

print("\nANSWER")
print(response.answer)

print("\nSOURCES")
for source in response.sources:
    print(
        f"{source.source_id}: "
        f"{source.source} | Page: {source.page}"
    )