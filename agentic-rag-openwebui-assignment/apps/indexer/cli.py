from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

from rich.console import Console

from llama_index.core.schema import Document

from libs.core.logging import configure_logging
from libs.core.settings import settings
from libs.core.rag.llamaindex_factory import configure_llamaindex_models
from libs.core.rag.docling_loader import extract_text_from_files
from libs.core.rag.chunking import chunk_documents
from libs.core.rag.vector_store import build_index_from_nodes


console = Console()


def _iter_files(input_dir: Path) -> list[Path]:
    exts = {".pdf", ".docx", ".pptx", ".txt", ".md", ".html"}
    paths: list[Path] = []
    for p in input_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in exts:
            paths.append(p)
    return paths


def ingest(input_dir: str) -> None:
    configure_logging(settings.log_level)
    configure_llamaindex_models()

    in_dir = Path(input_dir)
    if not in_dir.exists():
        raise FileNotFoundError(f"Input dir not found: {in_dir}")

    files = _iter_files(in_dir)
    console.print(f"[bold]Found {len(files)} files[/bold] in {in_dir}")

    parsed = extract_text_from_files(files)
    documents: list[Document] = []
    for d in parsed:
        documents.append(Document(text=d["text"], metadata=d["metadata"]))

    nodes = chunk_documents(documents, chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap)

    console.print(f"[bold]Chunked into {len(nodes)} nodes[/bold]")

    _ = build_index_from_nodes(nodes)
    console.print("[green]Indexing complete (PGVector).[/green]")


def main() -> None:
    parser = argparse.ArgumentParser(prog="indexer", description="Docling + LlamaIndex indexer")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ingest = sub.add_parser("ingest", help="Ingest documents into PGVector")
    p_ingest.add_argument("--input-dir", default=settings.docs_input_dir)

    args = parser.parse_args()
    if args.cmd == "ingest":
        ingest(args.input_dir)


if __name__ == "__main__":
    main()
