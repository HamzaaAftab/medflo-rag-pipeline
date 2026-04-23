"""
Embedding provider factory.

Creates three types of embedders used in the pipeline:

1. **Dense** -- semantic meaning vectors (NVIDIA or OpenAI).
   Used for: "heart attack" finds "myocardial infarction".

2. **Sparse** -- exact keyword vectors via BM25 (always fastembed).
   Used for: "Metformin 500mg" finds that exact drug/dose.

3. **Multimodal** -- text+image vectors (NVIDIA VLM only for now).
   Used for: searching X-ray charts and ECG graphs embedded in PDFs.

Dense and sparse are combined in hybrid search (Phase 6).
Multimodal is used for image chunks extracted from PDFs.
"""

from __future__ import annotations

import os

import structlog
from langchain_core.embeddings import Embeddings

from app.core.config import Settings

logger = structlog.get_logger()


# ── Dense Embeddings ─────────────────────────────────────────────────


def create_dense_embedder(settings: Settings) -> Embeddings:
    """Create a dense text embedding model (NVIDIA or OpenAI).

    Dense embeddings capture semantic meaning -- synonyms, paraphrases, and
    conceptual similarity all produce vectors that are close together.

    Returns an object with:
        .embed_query(text)       -> list[float]   (for search queries)
        .embed_documents(texts)  -> list[list[float]]  (for document chunks)
    """
    provider = settings.embedding_provider

    if provider == "nvidia":
        _ensure_nvidia_key(settings)
        from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings

        embedder = NVIDIAEmbeddings(
            model=settings.dense_embedding_model,
            truncate="END",  # if text > model context, trim from end
        )

    elif provider == "openai":
        _ensure_openai_key(settings)
        from langchain_openai import OpenAIEmbeddings

        embedder = OpenAIEmbeddings(model="text-embedding-3-large")

    else:
        raise ValueError(f"Unsupported embedding provider: {provider}")

    logger.info(
        "dense_embedder_created",
        provider=provider,
        model=settings.dense_embedding_model,
        dim=settings.dense_embedding_dim,
    )
    return embedder


# ── Sparse Embeddings (BM25) ────────────────────────────────────────


def create_sparse_embedder():
    """Create a BM25 sparse embedding model via fastembed.

    Sparse embeddings are NOT semantic -- they match exact keywords using
    term-frequency / inverse-document-frequency (TF-IDF) scoring.

    This is provider-independent: BM25 is a mathematical formula, not an
    AI model, so it always uses the same fastembed implementation.

    Returns a fastembed SparseTextEmbedding instance with:
        .embed(texts)  -> generator of SparseEmbedding(indices, values)
    """
    from fastembed import SparseTextEmbedding

    model_name = "Qdrant/bm25"
    embedder = SparseTextEmbedding(model_name=model_name)
    logger.info("sparse_embedder_created", model=model_name)
    return embedder


# ── Multimodal Embeddings (Vision-Language) ──────────────────────────


def create_multimodal_embedder(settings: Settings) -> Embeddings:
    """Create a multimodal (text + image) embedding model.

    This model maps BOTH text and images into the same 2048-dim vector space.
    When a user searches "blood sugar trend", the query vector will be close
    to both textual descriptions AND actual chart images of glucose trends.

    Currently only NVIDIA's VLM model is available for production use.
    """
    _ensure_nvidia_key(settings)
    from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings

    embedder = NVIDIAEmbeddings(
        model=settings.multimodal_embedding_model,
        truncate="END",
    )
    logger.info(
        "multimodal_embedder_created",
        model=settings.multimodal_embedding_model,
    )
    return embedder


# ── Helpers ──────────────────────────────────────────────────────────


def _ensure_nvidia_key(settings: Settings) -> None:
    if settings.nvidia_api_key:
        os.environ["NVIDIA_API_KEY"] = settings.nvidia_api_key


def _ensure_openai_key(settings: Settings) -> None:
    if settings.openai_api_key:
        os.environ["OPENAI_API_KEY"] = settings.openai_api_key
