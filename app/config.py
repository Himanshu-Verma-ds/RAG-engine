"""Central configuration.

Every tunable lives here and is sourced from environment variables, which are
loaded from a ``.env`` file at the project root using ``python-dotenv``.

Nothing else in the codebase reads ``os.environ`` directly; modules import
``get_settings()`` so configuration stays in one place and is easy to test.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

# Project root = parent of the ``app`` package directory.
BASE_DIR = Path(__file__).resolve().parent.parent

# Load .env once, on import. Values already present in the real environment
# take precedence over the file (override=False) which is the usual convention.
load_dotenv(BASE_DIR / ".env", override=False)


def _get_str(name: str, default: str) -> str:
    value = os.getenv(name)
    return value if value not in (None, "") else default


def _get_optional(name: str) -> Optional[str]:
    value = os.getenv(name)
    return value if value not in (None, "") else None


def _get_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _get_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _get_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on", "y"}


def _resolve_dir(name: str, default_rel: str) -> Path:
    raw = _get_str(name, default_rel)
    path = Path(raw)
    if not path.is_absolute():
        path = BASE_DIR / path
    path.mkdir(parents=True, exist_ok=True)
    return path


@dataclass(frozen=True)
class Settings:
    """Immutable view of all runtime configuration."""

    # --- Gemini / LangChain models ---------------------------------------
    google_api_key: str
    chat_model: str
    embedding_model: str
    llm_temperature: float
    max_output_tokens: int

    # --- Storage locations -----------------------------------------------
    documents_dir: Path
    vectorstore_dir: Path
    collection_name: str

    # --- Chunking ---------------------------------------------------------
    chunk_size: int
    chunk_overlap: int

    # --- Retrieval / hybrid search ---------------------------------------
    retrieval_k: int          # candidates pulled from EACH base retriever
    bm25_weight: float        # weight of the lexical (BM25) retriever
    semantic_weight: float    # weight of the dense (vector) retriever

    # --- Reranking --------------------------------------------------------
    reranker_enabled: bool
    reranker_model: Optional[str]
    rerank_top_n: int         # final number of passages sent to the LLM

    # --- Server -----------------------------------------------------------
    host: str
    port: int
    cors_allow_origins: str
    auto_ingest_on_startup: bool

    @property
    def manifest_path(self) -> Path:
        """Where the ingestion manifest (hash -> chunk ids) is stored."""
        return self.vectorstore_dir / "manifest.json"

    @property
    def has_api_key(self) -> bool:
        return bool(self.google_api_key)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Build (once) and return the application settings."""
    return Settings(
        google_api_key=_get_str("GOOGLE_API_KEY", ""),
        chat_model=_get_str("GEMINI_CHAT_MODEL", "gemini-2.0-flash"),
        embedding_model=_get_str("GEMINI_EMBEDDING_MODEL", "models/text-embedding-004"),
        llm_temperature=_get_float("LLM_TEMPERATURE", 0.2),
        max_output_tokens=_get_int("LLM_MAX_OUTPUT_TOKENS", 1024),
        documents_dir=_resolve_dir("DOCUMENTS_DIR", "data/documents"),
        vectorstore_dir=_resolve_dir("VECTORSTORE_DIR", "data/vectorstore"),
        collection_name=_get_str("COLLECTION_NAME", "rag_documents"),
        chunk_size=_get_int("CHUNK_SIZE", 1000),
        chunk_overlap=_get_int("CHUNK_OVERLAP", 150),
        retrieval_k=_get_int("RETRIEVAL_K", 10),
        bm25_weight=_get_float("BM25_WEIGHT", 0.4),
        semantic_weight=_get_float("SEMANTIC_WEIGHT", 0.6),
        reranker_enabled=_get_bool("RERANKER_ENABLED", True),
        reranker_model=_get_optional("RERANKER_MODEL"),
        rerank_top_n=_get_int("RERANK_TOP_N", 4),
        host=_get_str("HOST", "0.0.0.0"),
        port=_get_int("PORT", 8000),
        cors_allow_origins=_get_str("CORS_ALLOW_ORIGINS", "*"),
        auto_ingest_on_startup=_get_bool("AUTO_INGEST_ON_STARTUP", True),
    )
