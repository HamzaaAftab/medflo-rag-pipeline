"""
Ingestion API routes.

POST /ingest/upload  -- Upload a single PDF and run the full pipeline
POST /ingest/dir     -- Ingest all PDFs from a server-side directory
GET  /ingest/status  -- Check ingestion status for a file
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import structlog
from fastapi import APIRouter, Depends, HTTPException, UploadFile
from pydantic import BaseModel

from app.core.config import Settings
from app.core.dependencies import (
    get_dense_embedder,
    get_qdrant_store,
    get_settings,
    get_sparse_embedder,
)
from app.ingestion.chunker import MedicalChunker
from app.ingestion.embedder import MultiVectorEmbedder
from app.ingestion.pdf_parser import PDFParser
from app.ingestion.validators import (
    validate_chunks,
    validate_embeddings,
    validate_parsed_document,
)
from app.vectorstore.qdrant_store import QdrantStore

logger = structlog.get_logger()
router = APIRouter(prefix="/ingest", tags=["ingestion"])


class IngestResponse(BaseModel):
    filename: str
    status: str
    pages: int = 0
    chunks: int = 0
    points_stored: int = 0
    message: str = ""


class IngestDirRequest(BaseModel):
    directory: str
    """Server-side path to a directory containing PDFs."""


class IngestDirResponse(BaseModel):
    total_files: int
    completed: int
    failed: int
    skipped: int
    details: list[IngestResponse]


@router.post("/upload", response_model=IngestResponse)
async def ingest_upload(
    file: UploadFile,
    settings: Settings = Depends(get_settings),
    dense_embedder=Depends(get_dense_embedder),
    sparse_embedder=Depends(get_sparse_embedder),
    store: QdrantStore = Depends(get_qdrant_store),
):
    """Upload a single PDF and ingest it through the full pipeline.

    Steps: Parse → GATE 1 → Chunk → GATE 2 → Embed → GATE 3 → Store
    """
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted.")

    log = logger.bind(filename=file.filename)
    log.info("ingest_upload_start")

    # Save upload to temp file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = Path(tmp.name)

    try:
        # Parse
        parser = PDFParser(settings)
        parsed_doc = await parser.parse(tmp_path)
        parsed_doc.source_file = file.filename

        # GATE 1
        failures = validate_parsed_document(parsed_doc)
        if failures:
            return IngestResponse(
                filename=file.filename,
                status="failed",
                message=f"Gate 1 failed: {'; '.join(failures)}",
            )

        # Chunk
        chunker = MedicalChunker(settings)
        chunks = chunker.chunk(parsed_doc)

        # GATE 2
        failures = validate_chunks(chunks, file.filename)
        if failures:
            log.warning("gate2_warnings", count=len(failures))

        # Embed
        embedder = MultiVectorEmbedder(
            settings=settings,
            dense_embedder=dense_embedder,
            sparse_embedder=sparse_embedder,
        )
        embedding_result = embedder.embed(chunks, source_file=file.filename)

        # GATE 3
        failures = validate_embeddings(embedding_result, settings.dense_embedding_dim)
        if failures:
            return IngestResponse(
                filename=file.filename,
                status="failed",
                pages=parsed_doc.total_pages,
                chunks=len(chunks),
                message=f"Gate 3 failed: {'; '.join(failures)}",
            )

        # Store in Qdrant
        points = store.upsert(embedding_result)

        log.info("ingest_upload_complete", pages=parsed_doc.total_pages, chunks=len(chunks), points=points)

        return IngestResponse(
            filename=file.filename,
            status="completed",
            pages=parsed_doc.total_pages,
            chunks=len(chunks),
            points_stored=points,
            message=f"Successfully ingested {file.filename}",
        )

    except Exception as exc:
        log.error("ingest_upload_failed", error=str(exc))
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        tmp_path.unlink(missing_ok=True)


@router.get("/collection", tags=["ingestion"])
async def collection_info(store: QdrantStore = Depends(get_qdrant_store)):
    """Get current Qdrant collection statistics."""
    return store.get_collection_info()
