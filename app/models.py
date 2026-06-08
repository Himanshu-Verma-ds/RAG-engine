"""Pydantic models describing the API request and response payloads."""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, description="The user's question.")
    top_k: Optional[int] = Field(
        default=None,
        ge=1,
        le=20,
        description="Optional override for how many passages to ground on "
        "(cannot exceed RERANK_TOP_N).",
    )
    word_count: int = Field(
        default=1000,
        ge=100,
        le=4000,
        description="Approximate desired length of the answer, in words.",
    )


class Source(BaseModel):
    index: int = Field(..., description="Citation marker, e.g. [1].")
    document: str = Field(..., description="Source file name.")
    location: Optional[str] = Field(
        default=None, description="Page or section locator, e.g. 'page 4'."
    )
    snippet: str = Field(..., description="Short preview of the cited passage.")
    score: Optional[float] = Field(
        default=None, description="Reranker relevance score, if available."
    )


class QueryResponse(BaseModel):
    answer: str
    sources: List[Source]
    used_documents: bool = Field(
        ..., description="True when the answer was grounded on indexed documents."
    )


class IngestFileResult(BaseModel):
    file: str
    status: str  # "added" | "updated" | "skipped" | "error"
    chunks: int = 0
    detail: Optional[str] = None


class IngestResponse(BaseModel):
    results: List[IngestFileResult]
    total_documents: int
    total_chunks: int


class DocumentInfo(BaseModel):
    file: str
    chunks: int
    ingested_at: Optional[str] = None


class DocumentListResponse(BaseModel):
    documents: List[DocumentInfo]
    total_documents: int
    total_chunks: int


class HealthResponse(BaseModel):
    status: str
    api_key_configured: bool
    chat_model: str
    embedding_model: str
    reranker_enabled: bool
    total_documents: int
    total_chunks: int


class DeleteResponse(BaseModel):
    file: str
    status: str
    detail: Optional[str] = None
