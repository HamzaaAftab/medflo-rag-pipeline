"""Pydantic schemas for the query/retrieval flow."""

from __future__ import annotations

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    """Incoming user question."""

    question: str = Field(..., min_length=3, max_length=2000)
    source_file: str | None = Field(
        default=None,
        description="Filter results to a specific PDF file name.",
    )
    top_k: int = Field(default=5, ge=1, le=50)


class RetrievedChunk(BaseModel):
    """A single chunk returned from hybrid search + reranking."""

    content: str
    source_file: str
    page_number: int
    section_title: str
    chunk_type: str
    relevance_score: float


class QueryResponse(BaseModel):
    """Final answer with supporting evidence."""

    answer: str
    sources: list[RetrievedChunk]
    model_used: str
    total_chunks_searched: int
