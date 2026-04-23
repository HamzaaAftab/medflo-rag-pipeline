"""
Custom exception hierarchy for the RAG pipeline.

Every layer of the pipeline has its own exception class so that callers can
decide how to react: retry on transient EmbeddingError, skip the file on
ParsingError, alert on-call on VectorStoreError, etc.

All exceptions inherit from RAGPipelineError so you can also catch everything
with a single ``except RAGPipelineError``.
"""

from __future__ import annotations


class RAGPipelineError(Exception):
    """Base class for all pipeline errors."""

    def __init__(self, message: str, *, detail: dict | None = None) -> None:
        super().__init__(message)
        self.detail = detail or {}


# ── Ingestion Errors ─────────────────────────────────────────────────


class ParsingError(RAGPipelineError):
    """LlamaParse failed to extract content from a PDF."""


class ChunkingError(RAGPipelineError):
    """Semantic chunking produced invalid output."""


class EmbeddingError(RAGPipelineError):
    """Embedding API call failed (NVIDIA, OpenAI, fastembed)."""


# ── Storage Errors ───────────────────────────────────────────────────


class VectorStoreError(RAGPipelineError):
    """Qdrant operation failed (connection, upsert, search)."""


# ── Retrieval Errors ─────────────────────────────────────────────────


class RetrievalError(RAGPipelineError):
    """Hybrid search or reranking failed."""


class RerankingError(RAGPipelineError):
    """Cohere / NVIDIA reranker API call failed."""


# ── Generation Errors ────────────────────────────────────────────────


class GenerationError(RAGPipelineError):
    """LLM failed to generate a response."""


# ── Validation Errors ────────────────────────────────────────────────


class GateValidationError(RAGPipelineError):
    """A validation gate between pipeline steps detected invalid output."""
