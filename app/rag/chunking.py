
import hashlib

from app.ingestion.schemas import Document


DEFAULT_SEPARATORS = [
    "\n\n",
    "\n",
    ". ",
    " ",
    ""
]


def validate_chunk_parameters(
    chunk_size: int,
    overlap: int
) -> None:
    """Validate chunk size and overlap."""

    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")

    if overlap < 0:
        raise ValueError("Overlap cannot be negative.")

    if overlap >= chunk_size:
        raise ValueError(
            "Overlap must be smaller than chunk size."
        )


def create_chunk(
    content: str,
    original_document: Document,
    chunk_index: int,
    strategy: str,
    char_start: int | None = None,
    char_end: int | None = None
) -> Document:
    """Create a chunk while preserving original metadata."""

    metadata = original_document.metadata.copy()

    metadata.update({
        "chunk_index": chunk_index,
        "chunking_strategy": strategy,
    })

    if char_start is not None:
        metadata["char_start"] = char_start

    if char_end is not None:
        metadata["char_end"] = char_end

    # Generate a deterministic chunk identifier.
    identity = (
        f"{metadata.get('source', 'unknown')}:"
        f"{metadata.get('page', '')}:"
        f"{strategy}:"
        f"{chunk_index}:"
        f"{content}"
    )

    chunk_id = hashlib.sha256(
        identity.encode("utf-8")
    ).hexdigest()

    metadata["chunk_id"] = chunk_id

    return Document(
        content=content,
        metadata=metadata
    )


def fixed_size_chunking(
    document: Document,
    chunk_size: int = 500,
    overlap: int = 100
) -> list[Document]:
    """
    Split a document into fixed-size character windows.
    """

    validate_chunk_parameters(chunk_size, overlap)

    text = document.content.strip()

    if not text:
        return []

    chunks = []
    step_size = chunk_size - overlap

    start = 0
    chunk_index = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))

        content = text[start:end].strip()

        if content:
            chunks.append(
                create_chunk(
                    content=content,
                    original_document=document,
                    chunk_index=chunk_index,
                    strategy="fixed_size",
                    char_start=start,
                    char_end=end
                )
            )

            chunk_index += 1

        start += step_size

    return chunks


def split_recursively(
    text: str,
    chunk_size: int,
    separators: list[str]
) -> list[str]:
    """
    Recursively split text using preferred separators.

    If a piece is still too large, move to the next
    separator in the list.
    """

    if len(text) <= chunk_size:
        return [text] if text else []

    if not separators:
        # Last resort: split by character windows.
        return [
            text[i:i + chunk_size]
            for i in range(0, len(text), chunk_size)
        ]

    separator = separators[0]

    if separator == "":
        return [
            text[i:i + chunk_size]
            for i in range(0, len(text), chunk_size)
        ]

    parts = text.split(separator)

    pieces = []

    for index, part in enumerate(parts):

        # Restore separators so content is not lost.
        if index < len(parts) - 1:
            part += separator

        if not part:
            continue

        if len(part) > chunk_size:
            pieces.extend(
                split_recursively(
                    part,
                    chunk_size,
                    separators[1:]
                )
            )
        else:
            pieces.append(part)

    return pieces



def merge_pieces(
    pieces: list[str],
    chunk_size: int,
    overlap: int
) -> list[str]:
    """
    Merge text pieces into chunks while preserving
    complete pieces during overlap.

    This avoids cutting words in the middle.
    """

    chunks = []
    current_parts = []
    current_length = 0

    for piece in pieces:

        piece_length = len(piece)

        # A single piece must not exceed chunk_size.
        if piece_length > chunk_size:
            raise ValueError(
                "A text piece exceeds the configured chunk size."
            )

        # Add piece if it fits.
        if current_length + piece_length <= chunk_size:
            current_parts.append(piece)
            current_length += piece_length
            continue

        # Save the completed chunk.
        current = "".join(current_parts).strip()

        if current:
            chunks.append(current)

        # Build overlap using complete previous pieces.
        overlap_parts = []
        overlap_length = 0

        for previous_piece in reversed(current_parts):

            previous_length = len(previous_piece)

            if overlap_length + previous_length > overlap:
                break

            overlap_parts.insert(0, previous_piece)
            overlap_length += previous_length

        # Remove oldest overlap pieces if necessary.
        while (
            overlap_parts
            and overlap_length + piece_length > chunk_size
        ):
            removed = overlap_parts.pop(0)
            overlap_length -= len(removed)

        # Start the next chunk with preserved overlap.
        current_parts = overlap_parts + [piece]
        current_length = overlap_length + piece_length

    # Save remaining content.
    final_chunk = "".join(current_parts).strip()

    if final_chunk:
        chunks.append(final_chunk)

    return chunks



def recursive_chunking(
    document: Document,
    chunk_size: int = 500,
    overlap: int = 100,
    separators: list[str] | None = None
) -> list[Document]:
    """
    Split a document using recursive text separators.
    """

    validate_chunk_parameters(chunk_size, overlap)

    text = document.content.strip()

    if not text:
        return []

    if separators is None:
        separators = DEFAULT_SEPARATORS

    pieces = split_recursively(
        text=text,
        chunk_size=chunk_size,
        separators=separators
    )

    chunk_contents = merge_pieces(
        pieces=pieces,
        chunk_size=chunk_size,
        overlap=overlap
    )

    chunks = []

    for index, content in enumerate(chunk_contents):

        if not content.strip():
            continue

        chunks.append(
            create_chunk(
                content=content,
                original_document=document,
                chunk_index=index,
                strategy="recursive"
            )
        )

    return chunks
