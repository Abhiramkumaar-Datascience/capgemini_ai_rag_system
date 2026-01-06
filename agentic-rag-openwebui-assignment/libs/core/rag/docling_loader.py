from __future__ import annotations

from pathlib import Path
from typing import Iterable

from docling.document_converter import DocumentConverter


def extract_text_from_files(paths: Iterable[Path]) -> list[dict]:
    """Parse documents with Docling and return list of dicts with text + metadata."""
    converter = DocumentConverter()
    docs: list[dict] = []
    for p in paths:
        result = converter.convert(str(p))
        text = result.document.export_to_markdown()
        docs.append(
            {
                "text": text,
                "metadata": {
                    "source_path": str(p),
                    "source_name": p.name,
                },
            }
        )
    return docs
