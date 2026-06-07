"""File loaders.

Each supported file type maps to a LangChain loader. We normalise the
metadata afterwards so the rest of the pipeline can rely on a consistent
shape:

    metadata["source"] -> the file name (not the absolute path)
    metadata["page"]   -> 1-indexed page number (PDFs only)

PDFs are loaded page-by-page (PyPDFLoader) so that page numbers survive into
the chunks and can be surfaced as citations.
"""

from __future__ import annotations

from pathlib import Path
from typing import List

from langchain_community.document_loaders import (
    Docx2txtLoader,
    PyPDFLoader,
    TextLoader,
)
from langchain_core.documents import Document

from app.logging_config import get_logger

logger = get_logger(__name__)

# Extensions we know how to ingest.
SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".doc", ".txt", ".md", ".markdown"}


def is_supported(path: Path) -> bool:
    return path.suffix.lower() in SUPPORTED_EXTENSIONS


def load_document(path: Path) -> List[Document]:
    """Load a single file into a list of LangChain ``Document`` objects."""
    ext = path.suffix.lower()

    if ext == ".pdf":
        loader = PyPDFLoader(str(path))
    elif ext in {".docx", ".doc"}:
        loader = Docx2txtLoader(str(path))
    elif ext in {".txt", ".md", ".markdown"}:
        loader = TextLoader(str(path), encoding="utf-8", autodetect_encoding=True)
    else:
        raise ValueError(f"Unsupported file type: {path.suffix}")

    docs = loader.load()

    for doc in docs:
        # Always store just the file name as the citable source.
        doc.metadata["source"] = path.name
        # PyPDF pages are 0-indexed; humans expect 1-indexed page numbers.
        page = doc.metadata.get("page")
        if page is not None:
            try:
                doc.metadata["page"] = int(page) + 1
            except (TypeError, ValueError):
                doc.metadata.pop("page", None)

    logger.info("Loaded %s (%d raw section(s))", path.name, len(docs))
    return docs
