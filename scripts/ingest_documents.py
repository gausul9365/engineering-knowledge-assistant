
import logging

from app.ingestion.service import ingest_directory


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)


def main():
    result = ingest_directory("data/documents")

    print("\n========== INGESTION REPORT ==========")

    print(f"Total files: {result.total_files}")
    print(f"Successfully processed: {len(result.processed_files)}")
    print(f"Failed files: {len(result.failed_files)}")
    print(f"Unique documents: {len(result.documents)}")
    print(f"Duplicates removed: {result.duplicate_documents}")

    print("\n========== DOCUMENT PREVIEW ==========")

    for document in result.documents:
        print("\nSource:", document.metadata.get("source"))
        print("Page:", document.metadata.get("page", "N/A"))
        print("Content:", document.content[:200])

    if result.failed_files:
        print("\n========== FAILED FILES ==========")

        for failure in result.failed_files:
            print(failure["file"], "->", failure["error"])


if __name__ == "__main__":
    main()
