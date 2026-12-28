
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Document:
    """
    Standard representation of an ingested document.

    Attributes:
        content: Extracted text from the document.
        metadata: Source information such as filename,
                  file type, page number, and other details.
    """

    content: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.content, str):
            raise TypeError("Document content must be a string.")

        if not self.content.strip():
            raise ValueError("Document content cannot be empty.")

        if not isinstance(self.metadata, dict):
            raise TypeError("Document metadata must be a dictionary.")
