"""Vector store and embeddings.

  * Embeddings  -> Google Gemini via ``langchain-google-genai``.
  * Vector DB   -> Chroma (``langchain-chroma``): free, local, on-disk, and
                   persistent, so chunks are embedded once and reused.

Both are created lazily and cached as singletons so the whole process shares a
single Chroma client / collection.
"""

from __future__ import annotations

from functools import lru_cache
from typing import List

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from app.config import get_settings
from app.logging_config import get_logger

logger = get_logger(__name__)


@lru_cache(maxsize=1)
def get_embeddings() -> GoogleGenerativeAIEmbeddings:
    settings = get_settings()
    if not settings.has_api_key:
        raise RuntimeError(
            "GOOGLE_API_KEY is not set. Add it to your .env file before "
            "ingesting or querying."
        )
    logger.info("Initialising Gemini embeddings: %s", settings.embedding_model)
    return GoogleGenerativeAIEmbeddings(
        model=settings.embedding_model,
        google_api_key=settings.google_api_key,
    )


@lru_cache(maxsize=1)
def get_vectorstore() -> Chroma:
    settings = get_settings()
    logger.info("Opening Chroma collection '%s' at %s",
                settings.collection_name, settings.vectorstore_dir)
    return Chroma(
        collection_name=settings.collection_name,
        embedding_function=get_embeddings(),
        persist_directory=str(settings.vectorstore_dir),
    )


def get_all_documents(vectorstore: Chroma) -> List[Document]:
    """Reconstruct every stored chunk as a ``Document``.

    Chroma persists the dense vectors but BM25 needs the raw text in memory,
    so we read it all back from the collection to (re)build the lexical index.
    """
    data = vectorstore.get()  # includes documents + metadatas by default
    texts = data.get("documents") or []
    metas = data.get("metadatas") or []
    return [
        Document(page_content=text, metadata=meta or {})
        for text, meta in zip(texts, metas)
    ]


def chunk_count(vectorstore: Chroma) -> int:
    try:
        return vectorstore._collection.count()  # noqa: SLF001 - no public API
    except Exception:  # noqa: BLE001
        return len(get_all_documents(vectorstore))
