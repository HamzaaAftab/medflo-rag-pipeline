"""
Query API routes.

POST /query  -- Ask a question, get an answer with sources.
"""

from __future__ import annotations

import structlog
from fastapi import APIRouter, Depends, HTTPException

from app.core.config import Settings
from app.core.dependencies import (
    get_dense_embedder,
    get_llm,
    get_qdrant_store,
    get_reranker,
    get_settings,
    get_sparse_embedder,
)
from app.retrieval.chain import RAGChain
from app.schemas.query import QueryRequest, QueryResponse
from app.vectorstore.qdrant_store import QdrantStore

logger = structlog.get_logger()
router = APIRouter(prefix="/query", tags=["query"])


@router.post("", response_model=QueryResponse)
async def query_documents(
    request: QueryRequest,
    settings: Settings = Depends(get_settings),
    llm=Depends(get_llm),
    dense_embedder=Depends(get_dense_embedder),
    sparse_embedder=Depends(get_sparse_embedder),
    reranker=Depends(get_reranker),
    store: QdrantStore = Depends(get_qdrant_store),
):
    """Ask a question about the ingested medical documents.

    The RAG chain will:
    1. Embed your question using the same models as ingestion
    2. Hybrid-search Qdrant for relevant chunks
    3. Rerank results using Cohere cross-encoder
    4. Generate a grounded answer with source citations
    """
    log = logger.bind(question=request.question[:80])
    log.info("query_start")

    try:
        chain = RAGChain(
            settings=settings,
            llm=llm,
            dense_embedder=dense_embedder,
            sparse_embedder=sparse_embedder,
            reranker=reranker,
            qdrant_store=store,
        )

        response = await chain.query(request)
        log.info("query_complete", sources=len(response.sources))
        return response

    except Exception as exc:
        log.error("query_failed", error=str(exc))
        raise HTTPException(status_code=500, detail=str(exc)) from exc
