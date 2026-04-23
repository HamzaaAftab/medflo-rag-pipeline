"""
FastAPI application factory.

Usage:
    uvicorn app.main:app --reload          # development
    uvicorn app.main:app --workers 4       # production
"""

from __future__ import annotations

from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import get_settings
from app.core.logging import setup_logging

logger = structlog.get_logger()


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Startup and shutdown logic for the FastAPI app.

    Everything before ``yield`` runs at startup.
    Everything after ``yield`` runs at shutdown.
    """
    settings = get_settings()
    setup_logging(json_output=False, log_level="INFO")
    logger.info(
        "app_starting",
        llm_provider=settings.llm_provider,
        llm_model=settings.llm_model,
        embedding_provider=settings.embedding_provider,
        reranker_provider=settings.reranker_provider,
        qdrant_url=settings.qdrant_url,
    )
    yield
    logger.info("app_shutting_down")


def create_app() -> FastAPI:
    """Build and return a configured FastAPI application."""
    application = FastAPI(
        title="Medical RAG Pipeline",
        description="Production-grade healthcare RAG with hybrid search and multimodal embeddings",
        version="0.1.0",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Register route modules
    from app.routes.ingest import router as ingest_router
    from app.routes.query import router as query_router

    application.include_router(ingest_router)
    application.include_router(query_router)

    @application.get("/health", tags=["system"])
    async def health():
        """Basic liveness check -- returns 200 if the server is running."""
        return {"status": "ok", "version": "0.1.0"}

    return application


# Uvicorn needs a module-level app object
app = create_app()
