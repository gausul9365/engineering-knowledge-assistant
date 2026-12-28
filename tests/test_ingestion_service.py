
import pytest

from app.ingestion.service import (
    ingest_file,
    ingest_directory,
)


def test_ingest_directory_success(tmp_path):
    documents_dir = tmp_path / "documents"
    documents_dir.mkdir()

    (documents_dir / "a.txt").write_text(
        "FastAPI is a Python framework.",
        encoding="utf-8"
    )

    (documents_dir / "b.txt").write_text(
        "FastAPI   is a Python framework.",
        encoding="utf-8"
    )

    (documents_dir / "c.txt").write_text(
        "Chroma is a vector database.",
        encoding="utf-8"
    )

    result = ingest_directory(documents_dir)

    assert result.total_files == 3
    assert len(result.processed_files) == 3
    assert len(result.documents) == 2
    assert result.duplicate_documents == 1
    assert len(result.failed_files) == 0


def test_failure_does_not_stop_batch(tmp_path):
    documents_dir = tmp_path / "documents"
    documents_dir.mkdir()

    (documents_dir / "good.txt").write_text(
        "Valid document.",
        encoding="utf-8"
    )

    (documents_dir / "empty.txt").write_text(
        "",
        encoding="utf-8"
    )

    result = ingest_directory(documents_dir)

    assert len(result.documents) == 1
    assert len(result.processed_files) == 1
    assert len(result.failed_files) == 1

    assert result.failed_files[0]["file"] == "empty.txt"


def test_nested_directory_ingestion(tmp_path):
    documents_dir = tmp_path / "documents"
    nested_dir = documents_dir / "technical"

    nested_dir.mkdir(parents=True)

    (nested_dir / "guide.txt").write_text(
        "This is a nested document.",
        encoding="utf-8"
    )

    result = ingest_directory(documents_dir)

    assert len(result.documents) == 1
    assert result.processed_files[0] == "technical\\guide.txt"


def test_unsupported_files_are_ignored(tmp_path):
    documents_dir = tmp_path / "documents"
    documents_dir.mkdir()

    (documents_dir / "data.csv").write_text(
        "name,value",
        encoding="utf-8"
    )

    result = ingest_directory(documents_dir)

    assert result.total_files == 0
    assert len(result.documents) == 0


def test_missing_directory():
    with pytest.raises(FileNotFoundError):
        ingest_directory("missing_directory")


def test_ingest_single_file(tmp_path):
    file_path = tmp_path / "sample.txt"

    file_path.write_text(
        "Single file ingestion.",
        encoding="utf-8"
    )

    documents = ingest_file(file_path)

    assert len(documents) == 1
    assert documents[0].content == "Single file ingestion."
