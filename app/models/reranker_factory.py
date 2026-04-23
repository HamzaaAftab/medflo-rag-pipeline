"""
Reranker provider factory.

Creates the reranking model that acts as the second stage of retrieval:

  Stage 1 (hybrid search):  fast, returns ~20 candidates
  Stage 2 (reranker):       slow but precise, picks top 5

Why two stages?  Hybrid search uses bi-encoders (query and doc encoded
separately, then compared).  The reranker uses a cross-encoder (query + doc
fed TOGETHER into one model).  Cross-encoders are much more accurate but
too slow to run on the entire vector store -- so we only run them on the
top-20 candidates from stage 1.

Providers:
    cohere  -> CohereRerank (rerank-english-v3.0, 4096 token context)
    nvidia  -> NVIDIARerank (nv-rerankqa-mistral-4b-v3, 512 token context)
"""

from __future__ import annotations

import os

import structlog
from langchain_core.documents.compressor import BaseDocumentCompressor

from app.core.config import Settings

logger = structlog.get_logger()


def create_reranker(settings: Settings) -> BaseDocumentCompressor:
    """Build a reranker from the current configuration.

    Returns an object compatible with LangChain's
    ``ContextualCompressionRetriever``.  It has a single key method:

        .compress_documents(documents, query) -> ranked documents

    The ``top_n`` parameter controls how many documents survive reranking.
    In medical RAG we typically keep 5 -- enough context for accuracy,
    few enough to avoid confusing the LLM with irrelevant chunks.
    """
    provider = settings.reranker_provider
    model = settings.reranker_model
    top_n = settings.reranker_top_n

    if provider == "cohere":
        _ensure_cohere_key(settings)
        from langchain_cohere import CohereRerank

        reranker = CohereRerank(
            model=model,
            top_n=top_n,
            cohere_api_key=settings.cohere_api_key or os.environ.get("COHERE_API_KEY", ""),
        )

    elif provider == "nvidia":
        _ensure_nvidia_key(settings)
        from langchain_nvidia_ai_endpoints import NVIDIARerank

        reranker = NVIDIARerank(model=model, top_n=top_n)

    else:
        raise ValueError(f"Unsupported reranker provider: {provider}")

    logger.info(
        "reranker_created",
        provider=provider,
        model=model,
        top_n=top_n,
    )
    return reranker


# ── Helpers ──────────────────────────────────────────────────────────


def _ensure_cohere_key(settings: Settings) -> None:
    if settings.cohere_api_key:
        os.environ["COHERE_API_KEY"] = settings.cohere_api_key


def _ensure_nvidia_key(settings: Settings) -> None:
    if settings.nvidia_api_key:
        os.environ["NVIDIA_API_KEY"] = settings.nvidia_api_key
