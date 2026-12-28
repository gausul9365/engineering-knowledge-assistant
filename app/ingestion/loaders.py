
from pathlib import Path

from docx import Document as DocxDocument
from pypdf import PdfReader

from app.ingestion.schemas import Document


def load_txt(file_path: str | Path) -> list[Document]:
    """Extract text from a TXT file."""

    path = Path(file_path)

    content = path.read_text(encoding="utf-8")

    if not content.strip():
        raise ValueError(f"Empty TXT file: {path.name}")

    return [
        Document(
            content=content,
            metadata={
                "source": path.name,
                "file_type": "txt",
            },
        )
    ]


def load_pdf(file_path: str | Path) -> list[Document]:
    """Extract text from a PDF, preserving page numbers."""

    path = Path(file_path)
    reader = PdfReader(str(path))

    if reader.is_encrypted:
        raise ValueError(f"Encrypted PDF cannot be processed: {path.name}")

    documents = []

    for page_number, page in enumerate(reader.pages, start=1):
        content = page.extract_text() or ""

        # Skip pages that contain no extractable text.
        if not content.strip():
            continue

        documents.append(
            Document(
                content=content,
                metadata={
                    "source": path.name,
                    "file_type": "pdf",
                    "page": page_number,
                },
            )
        )

    if not documents:
        raise ValueError(
            f"No extractable text found in PDF: {path.name}. "
            "It may be scanned or empty."
        )

    return documents


def load_docx(file_path: str | Path) -> list[Document]:
    """Extract paragraphs and tables from a DOCX file."""

    path = Path(file_path)
    doc = DocxDocument(str(path))

    extracted_content = []

    # Extract paragraphs.
    for paragraph in doc.paragraphs:
        text = paragraph.text.strip()

        if text:
            extracted_content.append(text)

    # Extract tables.
    for table in doc.tables:
        for row in table.rows:
            cells = [
                cell.text.strip()
                for cell in row.cells
                if cell.text.strip()
            ]

            if cells:
                extracted_content.append(" | ".join(cells))

    content = "\n".join(extracted_content)

    if not content.strip():
        raise ValueError(f"No extractable text in DOCX: {path.name}")

    return [
        Document(
            content=content,
            metadata={
                "source": path.name,
                "file_type": "docx",
            },
        )
    ]


def load_document(file_path: str | Path) -> list[Document]:
    """
    Automatically select the correct loader
    based on the file extension.
    """

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    if not path.is_file():
        raise ValueError(f"Not a file: {path}")

    extension = path.suffix.lower()

    loaders = {
        ".txt": load_txt,
        ".pdf": load_pdf,
        ".docx": load_docx,
    }

    loader = loaders.get(extension)

    if loader is None:
        raise ValueError(
            f"Unsupported file format: {extension}"
        )

    return loader(path)
