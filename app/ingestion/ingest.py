"""Ingestion orchestrator.

Responsibilities:
  * Load -> chunk -> embed -> persist each document into Chroma.
  * Maintain a manifest (``manifest.json``) mapping each file to a content
    hash and the list of vector ids it produced. This lets us:
        - SKIP files that have not changed (so we never re-embed needlessly),
        - re-embed only the files that did change,
        - prune vectors for files that were deleted from the docs folder.

Because chunks are persisted in Chroma (a free, local, on-disk vector DB),
restarting the app does not require re-processing anything.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

from langchain_core.documents import Document

from app.config import get_settings
from app.ingestion.chunking import chunk_documents
from app.ingestion.loaders import SUPPORTED_EXTENSIONS, is_supported, load_document
from app.logging_config import get_logger
from app.retrieval.vectorstore import get_vectorstore

logger = get_logger(__name__)


# --------------------------------------------------------------------------- #
# Manifest helpers
# --------------------------------------------------------------------------- #
def load_manifest() -> Dict[str, dict]:
    path = get_settings().manifest_path
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        logger.warning("Manifest unreadable; starting fresh.")
        return {}


def save_manifest(manifest: Dict[str, dict]) -> None:
    path = get_settings().manifest_path
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def _chunk_ids(file_name: str, count: int) -> List[str]:
    """Deterministic, collision-free ids scoped to a file name."""
    return [f"{file_name}::chunk{i}" for i in range(count)]


# --------------------------------------------------------------------------- #
# Core ingestion
# --------------------------------------------------------------------------- #
def ingest_file(path: Path, manifest: Dict[str, dict] | None = None,
                persist: bool = True) -> dict:
    """Ingest one file. Returns a status dict (added / updated / skipped)."""
    owns_manifest = manifest is None
    if manifest is None:
        manifest = load_manifest()

    if not is_supported(path):
        return {"file": path.name, "status": "error", "chunks": 0,
                "detail": f"unsupported type {path.suffix}"}

    file_hash = _file_hash(path)
    existing = manifest.get(path.name)

    if existing and existing.get("hash") == file_hash:
        return {"file": path.name, "status": "skipped",
                "chunks": existing.get("chunks", 0), "detail": "unchanged"}

    vectorstore = get_vectorstore()

    # File changed -> drop its previous vectors before re-adding.
    if existing and existing.get("ids"):
        try:
            vectorstore.delete(ids=existing["ids"])
        except Exception as exc:  # noqa: BLE001 - non-fatal cleanup
            logger.warning("Could not delete old vectors for %s: %s", path.name, exc)

    try:
        docs = load_document(path)
        chunks = chunk_documents(docs)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Failed to process %s", path.name)
        return {"file": path.name, "status": "error", "chunks": 0, "detail": str(exc)}

    if not chunks:
        return {"file": path.name, "status": "error", "chunks": 0,
                "detail": "no extractable text"}

    ids = _chunk_ids(path.name, len(chunks))
    vectorstore.add_documents(documents=chunks, ids=ids)

    manifest[path.name] = {
        "hash": file_hash,
        "ids": ids,
        "chunks": len(chunks),
        "ingested_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if owns_manifest and persist:
        save_manifest(manifest)

    status = "updated" if existing else "added"
    logger.info("%s %s (%d chunks)", status.capitalize(), path.name, len(chunks))
    return {"file": path.name, "status": status, "chunks": len(chunks)}


def sync_documents() -> List[dict]:
    """Ingest every supported file in the documents folder and prune deletes."""
    settings = get_settings()
    manifest = load_manifest()
    results: List[dict] = []

    on_disk = {
        p.name: p
        for p in sorted(settings.documents_dir.iterdir())
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    }

    # Add / update.
    for name, path in on_disk.items():
        results.append(ingest_file(path, manifest=manifest, persist=False))

    # Prune files that disappeared from the folder.
    vectorstore = get_vectorstore()
    for name in list(manifest.keys()):
        if name not in on_disk:
            ids = manifest[name].get("ids", [])
            if ids:
                try:
                    vectorstore.delete(ids=ids)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Could not prune %s: %s", name, exc)
            manifest.pop(name, None)
            results.append({"file": name, "status": "removed", "chunks": 0,
                            "detail": "file no longer on disk"})

    save_manifest(manifest)
    return results


def remove_document(file_name: str) -> dict:
    """Delete a single document's file + vectors + manifest entry."""
    settings = get_settings()
    manifest = load_manifest()
    entry = manifest.pop(file_name, None)

    if entry and entry.get("ids"):
        try:
            get_vectorstore().delete(ids=entry["ids"])
        except Exception as exc:  # noqa: BLE001
            return {"file": file_name, "status": "error", "detail": str(exc)}

    file_path = settings.documents_dir / file_name
    if file_path.exists():
        file_path.unlink()

    save_manifest(manifest)
    if entry is None and not file_path.exists():
        return {"file": file_name, "status": "not_found"}
    return {"file": file_name, "status": "removed"}


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def list_documents() -> List[dict]:
    manifest = load_manifest()
    return [
        {"file": name, "chunks": meta.get("chunks", 0),
         "ingested_at": meta.get("ingested_at")}
        for name, meta in sorted(manifest.items())
    ]


def corpus_stats() -> dict:
    manifest = load_manifest()
    return {
        "total_documents": len(manifest),
        "total_chunks": sum(m.get("chunks", 0) for m in manifest.values()),
    }


# --------------------------------------------------------------------------- #
# CLI entry point: ``python -m app.ingestion.ingest``
# --------------------------------------------------------------------------- #
def main() -> None:
    logger.info("Scanning %s ...", get_settings().documents_dir)
    for result in sync_documents():
        logger.info("  %-10s %s", result["status"], result["file"])
    stats = corpus_stats()
    logger.info("Done. %d document(s), %d chunk(s) indexed.",
                stats["total_documents"], stats["total_chunks"])


if __name__ == "__main__":
    main()
