
import hashlib
import re
import unicodedata

from app.ingestion.schemas import Document


def clean_text(text: str) -> str:
    """
    Normalize extracted text without destroying its meaning.
    """

    if not isinstance(text, str):
        raise TypeError("Input text must be a string.")

    # Normalize Unicode characters.
    text = unicodedata.normalize("NFKC", text)

    # Remove null characters.
    text = text.replace("\x00", "")

    # Normalize Windows and old Mac line endings.
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Replace tabs and repeated horizontal whitespace.
    text = re.sub(r"[^\S\n]+", " ", text)

    # Remove unnecessary spaces at line boundaries.
    text = re.sub(r" *\n *", "\n", text)

    # Keep at most one blank line between paragraphs.
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def preprocess_document(document: Document) -> Document:
    """
    Clean a document while preserving its metadata.
    """

    cleaned_content = clean_text(document.content)

    if not cleaned_content:
        raise ValueError(
            f"Document became empty after cleaning: "
            f"{document.metadata.get('source', 'unknown')}"
        )

    return Document(
        content=cleaned_content,
        metadata=document.metadata.copy()
    )


def get_content_hash(content: str) -> str:
    """
    Generate a SHA256 hash for normalized document content.
    """

    normalized_content = clean_text(content)

    return hashlib.sha256(
        normalized_content.encode("utf-8")
    ).hexdigest()


def deduplicate_documents(
    documents: list[Document]
) -> list[Document]:
    """
    Remove documents with identical normalized content.

    Keep the first document and preserve the source information
    of duplicates in its metadata.
    """

    unique_documents = {}
    result = []

    for document in documents:
        content_hash = get_content_hash(document.content)

        if content_hash not in unique_documents:
            unique_document = preprocess_document(document)

            unique_document.metadata["content_hash"] = content_hash
            unique_document.metadata["duplicate_sources"] = []

            unique_documents[content_hash] = unique_document
            result.append(unique_document)

        else:
            existing_document = unique_documents[content_hash]

            duplicate_source = {
                "source": document.metadata.get("source"),
                "page": document.metadata.get("page")
            }

            existing_document.metadata["duplicate_sources"].append(
                duplicate_source
            )

    return result
