
from app.ingestion.service import ingest_directory
from app.rag.chunking import (
    fixed_size_chunking,
    recursive_chunking
)


def main():
    result = ingest_directory("data/documents")

    print(f"Documents loaded: {len(result.documents)}")

    for document in result.documents:

        print("\n" + "=" * 60)
        print("SOURCE:", document.metadata.get("source"))
        print("=" * 60)

        fixed_chunks = fixed_size_chunking(
            document,
            chunk_size=500,
            overlap=100
        )

        recursive_chunks = recursive_chunking(
            document,
            chunk_size=500,
            overlap=100
        )

        print("\nFIXED-SIZE CHUNKS:", len(fixed_chunks))

        for chunk in fixed_chunks:
            print(
                f"\nChunk {chunk.metadata['chunk_index']}"
                f" | Characters: {len(chunk.content)}"
            )
            print(chunk.content)

        print("\nRECURSIVE CHUNKS:", len(recursive_chunks))

        for chunk in recursive_chunks:
            print(
                f"\nChunk {chunk.metadata['chunk_index']}"
                f" | Characters: {len(chunk.content)}"
            )
            print(chunk.content)


if __name__ == "__main__":
    main()
