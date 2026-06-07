"""Chunking.

A ``RecursiveCharacterTextSplitter`` splits documents on natural boundaries
(paragraphs -> sentences -> words) so chunks stay semantically coherent.

``add_start_index=True`` records the character offset of each chunk inside its
parent document; we expose that as a "section" locator for files that have no
page numbers (txt / docx / md).
"""

from __future__ import annotations

from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import get_settings
from app.logging_config import get_logger

logger = get_logger(__name__)


def chunk_documents(docs: List[Document]) -> List[Document]:
    settings = get_settings()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        add_start_index=True,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)

    # Per-file running index so a chunk can be referenced as "chunk N".
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = i

    logger.info("Split %d section(s) into %d chunk(s)", len(docs), len(chunks))
    return chunks
