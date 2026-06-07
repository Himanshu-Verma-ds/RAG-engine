"""Hybrid search.

Combines two complementary retrievers with an ``EnsembleRetriever`` (which
fuses their results using Reciprocal Rank Fusion):

  * BM25Retriever  -> classic lexical / keyword search (great for exact terms,
                      names, codes, acronyms).
  * Chroma vectors -> dense semantic search (great for paraphrases / meaning).

The lexical index is rebuilt from the persisted Chroma contents, so it always
reflects the current corpus.
"""

from __future__ import annotations

from typing import Optional

try:  # langchain < 1.0 exposed this under ``langchain.retrievers``
    from langchain.retrievers import EnsembleRetriever
except ModuleNotFoundError:  # langchain >= 1.0 moved it to ``langchain_classic``
    from langchain_classic.retrievers import EnsembleRetriever
from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_core.retrievers import BaseRetriever

from app.config import get_settings
from app.logging_config import get_logger
from app.retrieval.vectorstore import get_all_documents

logger = get_logger(__name__)


def build_hybrid_retriever(vectorstore: Chroma) -> Optional[BaseRetriever]:
    """Return a BM25+semantic ensemble, or ``None`` if the corpus is empty."""
    settings = get_settings()
    documents = get_all_documents(vectorstore)

    if not documents:
        logger.info("No documents indexed yet; hybrid retriever unavailable.")
        return None

    # Lexical retriever (in-memory, rebuilt from persisted chunks).
    bm25 = BM25Retriever.from_documents(documents)
    bm25.k = settings.retrieval_k

    # Dense semantic retriever (served from Chroma).
    semantic = vectorstore.as_retriever(
        search_kwargs={"k": settings.retrieval_k}
    )

    ensemble = EnsembleRetriever(
        retrievers=[bm25, semantic],
        weights=[settings.bm25_weight, settings.semantic_weight],
    )
    logger.info(
        "Hybrid retriever ready over %d chunks (bm25=%.2f, semantic=%.2f, k=%d)",
        len(documents), settings.bm25_weight, settings.semantic_weight,
        settings.retrieval_k,
    )
    return ensemble
