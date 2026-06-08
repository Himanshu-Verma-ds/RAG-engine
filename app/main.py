"""FastAPI application.

Exposes the RAG engine over HTTP and serves the static frontend.

Endpoints (all under /api):
    POST   /api/upload                 multipart upload + ingest one file
    POST   /api/ingest                 (re)scan the documents folder
    GET    /api/documents              list indexed documents
    DELETE /api/documents/{file}       remove a document (file + vectors)
    POST   /api/query                  ask a question -> answer + citations
    GET    /api/health                 status / model / corpus info

The single-page frontend is served at /.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app import __version__
from app.config import get_settings
from app.ingestion.ingest import (
    corpus_stats,
    ingest_file,
    list_documents,
    remove_document,
    sync_documents,
)
from app.ingestion.loaders import SUPPORTED_EXTENSIONS
from app.logging_config import get_logger
from app.models import (
    DeleteResponse,
    DocumentInfo,
    DocumentListResponse,
    HealthResponse,
    IngestFileResult,
    IngestResponse,
    QueryRequest,
    QueryResponse,
)
from app.rag.engine import get_engine

logger = get_logger(__name__)
settings = get_settings()

app = FastAPI(
    title="RAG Engine",
    version=__version__,
    description="Hybrid (BM25 + semantic) RAG over your documents, powered by "
    "Gemini, with reranking and citations.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in settings.cors_allow_origins.split(",")],
    allow_methods=["*"],
    allow_headers=["*"],
)

_SAFE_NAME = re.compile(r"[^A-Za-z0-9._ -]")


def _safe_filename(name: str) -> str:
    name = Path(name).name  # strip any path components
    return _SAFE_NAME.sub("_", name).strip() or "upload"


def _refresh_engine_quietly() -> None:
    """Rebuild the retriever after ingestion; ignore engine-init errors here."""
    try:
        get_engine().refresh()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not refresh engine: %s", exc)


# --------------------------------------------------------------------------- #
# Lifecycle
# --------------------------------------------------------------------------- #
@app.on_event("startup")
def _on_startup() -> None:
    logger.info("RAG Engine v%s starting up.", __version__)
    if not settings.has_api_key:
        logger.warning("GOOGLE_API_KEY not set - ingestion & queries will fail "
                       "until it is configured in .env.")
        return
    if settings.auto_ingest_on_startup:
        try:
            results = sync_documents()
            changed = [r for r in results if r["status"] not in ("skipped",)]
            logger.info("Startup sync: %d file(s) changed, corpus has %s.",
                        len(changed), corpus_stats())
            _refresh_engine_quietly()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Startup ingestion skipped: %s", exc)


# --------------------------------------------------------------------------- #
# API routes
# --------------------------------------------------------------------------- #
@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    stats = corpus_stats()
    return HealthResponse(
        status="ok",
        api_key_configured=settings.has_api_key,
        chat_model=settings.chat_model,
        embedding_model=settings.embedding_model,
        reranker_enabled=settings.reranker_enabled,
        total_documents=stats["total_documents"],
        total_chunks=stats["total_chunks"],
    )


@app.post("/api/upload", response_model=IngestFileResult)
async def upload(file: UploadFile = File(...)) -> IngestFileResult:
    ext = Path(file.filename or "").suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type '{ext}'. Allowed: "
            f"{', '.join(sorted(SUPPORTED_EXTENSIONS))}",
        )

    dest = settings.documents_dir / _safe_filename(file.filename or "upload")
    try:
        with dest.open("wb") as out:
            shutil.copyfileobj(file.file, out)
    finally:
        await file.close()

    if not settings.has_api_key:
        raise HTTPException(status_code=503,
                            detail="GOOGLE_API_KEY not configured.")

    result = ingest_file(dest)
    _refresh_engine_quietly()
    return IngestFileResult(**result)


@app.post("/api/ingest", response_model=IngestResponse)
def ingest() -> IngestResponse:
    if not settings.has_api_key:
        raise HTTPException(status_code=503,
                            detail="GOOGLE_API_KEY not configured.")
    results = sync_documents()
    _refresh_engine_quietly()
    stats = corpus_stats()
    return IngestResponse(
        results=[IngestFileResult(**r) for r in results],
        total_documents=stats["total_documents"],
        total_chunks=stats["total_chunks"],
    )


@app.get("/api/documents", response_model=DocumentListResponse)
def documents() -> DocumentListResponse:
    docs = list_documents()
    stats = corpus_stats()
    return DocumentListResponse(
        documents=[DocumentInfo(**d) for d in docs],
        total_documents=stats["total_documents"],
        total_chunks=stats["total_chunks"],
    )


@app.delete("/api/documents/{file_name}", response_model=DeleteResponse)
def delete_document(file_name: str) -> DeleteResponse:
    result = remove_document(_safe_filename(file_name))
    _refresh_engine_quietly()
    if result["status"] == "not_found":
        raise HTTPException(status_code=404, detail=f"{file_name} not found.")
    return DeleteResponse(**result)


@app.post("/api/query", response_model=QueryResponse)
def query(req: QueryRequest) -> QueryResponse:
    if not settings.has_api_key:
        raise HTTPException(status_code=503,
                            detail="GOOGLE_API_KEY not configured.")
    try:
        result = get_engine().answer(req.question, top_k=req.top_k, word_count=req.word_count)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Query failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return QueryResponse(**result)


# --------------------------------------------------------------------------- #
# Static frontend (mounted last so /api routes win)
# --------------------------------------------------------------------------- #
_FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
if _FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(_FRONTEND_DIR), html=True),
              name="frontend")
