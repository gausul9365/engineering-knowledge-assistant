
from pathlib import Path

import pytest
from docx import Document as DocxDocument
from pypdf import PdfWriter

from app.ingestion.loaders import (
    load_txt,
    load_pdf,
    load_docx,
    load_document,
)


def test_load_txt(tmp_path):
    file_path = tmp_path / "sample.txt"
    file_path.write_text("Hello RAG", encoding="utf-8")

    documents = load_txt(file_path)

    assert len(documents) == 1
    assert documents[0].content == "Hello RAG"
    assert documents[0].metadata["source"] == "sample.txt"
    assert documents[0].metadata["file_type"] == "txt"


def test_empty_txt(tmp_path):
    file_path = tmp_path / "empty.txt"
    file_path.write_text("", encoding="utf-8")

    with pytest.raises(ValueError):
        load_txt(file_path)


def test_load_docx(tmp_path):
    file_path = tmp_path / "sample.docx"

    doc = DocxDocument()
    doc.add_paragraph("FastAPI is a Python framework.")

    table = doc.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Database"
    table.rows[0].cells[1].text = "Chroma"

    doc.save(file_path)

    documents = load_docx(file_path)

    assert len(documents) == 1
    assert "FastAPI" in documents[0].content
    assert "Database | Chroma" in documents[0].content


def test_load_pdf(tmp_path):
    file_path = tmp_path / "sample.pdf"

    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.write(str(file_path))

    # Blank PDFs have no extractable text.
    with pytest.raises(ValueError):
        load_pdf(file_path)


def test_unsupported_format(tmp_path):
    file_path = tmp_path / "sample.csv"
    file_path.write_text("a,b", encoding="utf-8")

    with pytest.raises(ValueError):
        load_document(file_path)


def test_missing_file(tmp_path):
    file_path = tmp_path / "missing.txt"

    with pytest.raises(FileNotFoundError):
        load_document(file_path)
