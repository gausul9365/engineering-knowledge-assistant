
import logging

from dataclasses import dataclass, field
from pathlib import Path

from app.ingestion.schemas import Document
from app.ingestion.loaders import load_document
from app.ingestion.preprocess import deduplicate_documents


logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".docx"}


@dataclass
class IngestionResult:
    """Result of a batch document ingestion operation."""

    documents: list[Document] = field(default_factory=list)
    processed_files: list[str] = field(default_factory=list)
    failed_files: list[dict[str, str]] = field(default_factory=list)
    total_files: int = 0
    duplicate_documents: int = 0


def ingest_file(file_path: str | Path) -> list[Document]:
    """
    Load one document using the appropriate loader.
    """

    return load_document(file_path)


def ingest_directory(directory_path: str | Path) -> IngestionResult:
    """
    Ingest all supported documents inside a directory.

    A failed file does not stop the remaining files.
    """

    directory = Path(directory_path)

    if not directory.exists():
        raise FileNotFoundError(
            f"Directory not found: {directory}"
        )

    if not directory.is_dir():
        raise NotADirectoryError(
            f"Expected a directory: {directory}"
        )

    file_paths = sorted(
        path
        for path in directory.rglob("*")
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    result = IngestionResult(total_files=len(file_paths))

    all_documents = []

    for file_path in file_paths:
        relative_path = str(file_path.relative_to(directory))

        try:
            documents = ingest_file(file_path)

            all_documents.extend(documents)
            result.processed_files.append(relative_path)

            logger.info("Successfully loaded: %s", relative_path)

        except Exception as exc:
            result.failed_files.append({
                "file": relative_path,
                "error": str(exc)
            })

            logger.exception(
                "Failed to ingest file: %s",
                relative_path
            )

    # Normalize documents and remove exact duplicates.
    unique_documents = deduplicate_documents(all_documents)

    result.documents = unique_documents

    result.duplicate_documents = (
        len(all_documents) - len(unique_documents)
    )

    return result
