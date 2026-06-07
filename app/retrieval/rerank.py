"""Reranking.

After hybrid search returns a candidate pool, a cross-encoder reranker scores
each (query, passage) pair and keeps only the most relevant ``RERANK_TOP_N``.
This sharply improves precision before passages reach the LLM.

We use FlashRank (free, local, lightweight ONNX cross-encoders) wrapped in a
``ContextualCompressionRetriever``. If FlashRank is unavailable or fails to
load, reranking is skipped gracefully and the raw hybrid results are used.
"""

from __future__ import annotations

from typing import Optional

try:  # langchain < 1.0 exposed this under ``langchain.retrievers``
    from langchain.retrievers import ContextualCompressionRetriever
except ModuleNotFoundError:  # langchain >= 1.0 moved it to ``langchain_classic``
    from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_core.retrievers import BaseRetriever

from app.config import get_settings
from app.logging_config import get_logger

logger = get_logger(__name__)


def _build_reranker():
    """Instantiate a FlashRank reranker, or return ``None`` on failure."""
    settings = get_settings()
    try:
        from langchain_community.document_compressors import FlashrankRerank

        kwargs = {"top_n": settings.rerank_top_n}
        if settings.reranker_model:
            kwargs["model"] = settings.reranker_model
        reranker = FlashrankRerank(**kwargs)
        logger.info("FlashRank reranker ready (top_n=%d, model=%s)",
                    settings.rerank_top_n, settings.reranker_model or "default")
        return reranker
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Reranker disabled (FlashRank unavailable: %s). "
            "Install with `pip install flashrank` for higher precision.", exc
        )
        return None


def wrap_with_reranker(base_retriever: BaseRetriever) -> BaseRetriever:
    """Wrap a retriever with reranking when enabled & available."""
    settings = get_settings()
    if not settings.reranker_enabled:
        logger.info("Reranking disabled via configuration.")
        return base_retriever

    reranker = _build_reranker()
    if reranker is None:
        return base_retriever

    return ContextualCompressionRetriever(
        base_compressor=reranker,
        base_retriever=base_retriever,
    )
