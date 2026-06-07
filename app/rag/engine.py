"""The RAG engine.

Pipeline for a question:

    question
       |
       v
   hybrid retriever  (BM25  +  semantic)        <- retrieval/hybrid.py
       |
       v
   reranker          (FlashRank cross-encoder)  <- retrieval/rerank.py
       |
       v
   context builder   (numbered, with citations)
       |
       v
   Gemini chat model (LangChain ChatGoogleGenerativeAI)
       |
       v
   {answer, sources}

The retriever pipeline is built once and cached. Call ``refresh()`` after
ingesting documents so the lexical (BM25) index picks up the new chunks.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.retrievers import BaseRetriever
from langchain_google_genai import ChatGoogleGenerativeAI

from app.config import get_settings
from app.logging_config import get_logger
from app.rag.prompts import build_prompt
from app.retrieval.hybrid import build_hybrid_retriever
from app.retrieval.rerank import wrap_with_reranker
from app.retrieval.vectorstore import get_vectorstore

logger = get_logger(__name__)

SNIPPET_CHARS = 240


def _location(metadata: dict) -> Optional[str]:
    """Human-readable locator used in citations."""
    if metadata.get("page") is not None:
        return f"page {metadata['page']}"
    start = metadata.get("start_index")
    if start is not None:
        return f"section @ char {start}"
    if metadata.get("chunk_index") is not None:
        return f"chunk {metadata['chunk_index']}"
    return None


def _snippet(text: str) -> str:
    text = " ".join(text.split())
    return text[:SNIPPET_CHARS] + ("..." if len(text) > SNIPPET_CHARS else "")


class RAGEngine:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.vectorstore = get_vectorstore()
        self.llm = ChatGoogleGenerativeAI(
            model=self.settings.chat_model,
            google_api_key=self.settings.google_api_key,
            temperature=self.settings.llm_temperature,
            max_output_tokens=self.settings.max_output_tokens,
        )
        # Reusable prompt -> LLM -> string chain.
        self._chain = build_prompt() | self.llm | StrOutputParser()
        self._retriever: Optional[BaseRetriever] = None
        self._built = False

    # ----------------------------------------------------------------- #
    # Retriever lifecycle
    # ----------------------------------------------------------------- #
    def refresh(self) -> None:
        """Rebuild the retriever pipeline (call after ingestion)."""
        self._retriever = None
        self._built = False
        self._ensure_retriever()

    def _ensure_retriever(self) -> Optional[BaseRetriever]:
        if not self._built:
            base = build_hybrid_retriever(self.vectorstore)
            self._retriever = wrap_with_reranker(base) if base else None
            self._built = True
        return self._retriever

    # ----------------------------------------------------------------- #
    # Context formatting
    # ----------------------------------------------------------------- #
    @staticmethod
    def _format_context(docs: List[Document]) -> Tuple[str, List[dict]]:
        blocks: List[str] = []
        sources: List[dict] = []
        for i, doc in enumerate(docs, start=1):
            name = doc.metadata.get("source", "unknown")
            loc = _location(doc.metadata)
            header = f"[{i}] (source: {name}" + (f", {loc}" if loc else "") + ")"
            blocks.append(f"{header}\n{doc.page_content}")

            score = doc.metadata.get("relevance_score")
            sources.append(
                {
                    "index": i,
                    "document": name,
                    "location": loc,
                    "snippet": _snippet(doc.page_content),
                    "score": round(float(score), 4) if score is not None else None,
                }
            )
        return "\n\n".join(blocks), sources

    # ----------------------------------------------------------------- #
    # Public API
    # ----------------------------------------------------------------- #
    def answer(self, question: str, top_k: Optional[int] = None) -> dict:
        retriever = self._ensure_retriever()

        if retriever is None:
            # No documents indexed -> answer from the model's own knowledge.
            logger.info("Answering without document context (empty corpus).")
            text = self._chain.invoke(
                {"context": "(no documents are indexed yet)", "question": question}
            )
            return {"answer": text, "sources": [], "used_documents": False}

        docs = retriever.invoke(question)
        if top_k:
            docs = docs[:top_k]

        context, sources = self._format_context(docs)
        text = self._chain.invoke({"context": context, "question": question})
        return {"answer": text, "sources": sources, "used_documents": bool(docs)}


# --------------------------------------------------------------------------- #
# Lazy singleton accessor
# --------------------------------------------------------------------------- #
_engine: Optional[RAGEngine] = None


def get_engine() -> RAGEngine:
    """Build the engine on first use; raises if the API key is missing."""
    global _engine
    if _engine is None:
        _engine = RAGEngine()
    return _engine


def reset_engine() -> None:
    global _engine
    _engine = None
