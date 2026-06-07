#!/usr/bin/env python
"""Entry point: launch the RAG Engine web server.

Usage:
    python run.py                 # start the API + frontend
    rag-engine                    # same, if installed via `pip install -e .`

Configuration is read from .env (see .env.example).
"""

from __future__ import annotations

import uvicorn

from app.config import get_settings
from app.logging_config import get_logger

logger = get_logger("rag_engine")


def main() -> None:
    settings = get_settings()
    logger.info("Serving RAG Engine on http://%s:%d", settings.host, settings.port)
    logger.info("Open the console:        http://localhost:%d", settings.port)
    logger.info("API docs (Swagger):      http://localhost:%d/docs", settings.port)
    if not settings.has_api_key:
        logger.warning("GOOGLE_API_KEY is empty - set it in .env before querying.")
    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        reload=True,
    )


if __name__ == "__main__":
    main()
