"""
FastAPI dependency injection providers.

These functions are used with ``Depends()`` in route handlers to inject
pre-configured objects.  Heavy objects (LLM, embedders) are cached so they
are created once at first use and reused across all requests.

Example usage in a route:

    from fastapi import Depends
    from app.core.dependencies import get_llm

    @router.post("/chat")
    async def chat(llm = Depends(get_llm)):
        response = llm.invoke("Hello")
        ...

Why dependency injection?
    - Objects are created ONCE, not per-request (performance).
    - Routes stay thin -- they receive ready-to-use objects.
    - Testing is easy -- override a dependency with a mock.
"""

from __future__ import annotations

from functools import lru_cache

from app.core.config import Settings


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance (loaded once, reused forever).

    ``lru_cache`` ensures the .env file is read only once.  If you need to
    reload settings (e.g. in tests), call ``get_settings.cache_clear()``.
    """
    return Settings()


@lru_cache
def get_llm():
    """Return a cached LLM instance based on current settings."""
    from app.models.llm_factory import create_llm

    return create_llm(get_settings())


@lru_cache
def get_dense_embedder():
    """Return a cached dense embedding model."""
    from app.models.embedding_factory import create_dense_embedder

    return create_dense_embedder(get_settings())


@lru_cache
def get_sparse_embedder():
    """Return a cached sparse (BM25) embedding model."""
    from app.models.embedding_factory import create_sparse_embedder

    return create_sparse_embedder()


@lru_cache
def get_multimodal_embedder():
    """Return a cached multimodal (text+image) embedding model."""
    from app.models.embedding_factory import create_multimodal_embedder

    return create_multimodal_embedder(get_settings())


@lru_cache
def get_reranker():
    """Return a cached reranker model."""
    from app.models.reranker_factory import create_reranker

    return create_reranker(get_settings())


@lru_cache
def get_qdrant_store():
    """Return a cached QdrantStore instance."""
    from app.vectorstore.qdrant_store import QdrantStore

    store = QdrantStore(get_settings())
    store.ensure_collection()
    return store
