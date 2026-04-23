"""
Ingestion pipeline orchestrator.

Coordinates the full ETL flow for a directory of PDF files:

    For each PDF:
        1. PARSE  → ParsedDocument    (validate with GATE 1)
        2. CHUNK  → List[Chunk]       (validate with GATE 2)
        3. EMBED  → EmbeddingResult   (validate with GATE 3)
        4. STORE  → Qdrant upsert     (validate with GATE 4 -- Phase 4)

Key production features:
  - **Resume**: saves a JSON manifest after each file; on restart, skips
    already-completed files.
  - **Isolation**: one bad PDF does not crash the entire 120-file pipeline.
  - **Progress**: logs progress after each file (45/120 complete).
  - **Gates**: validates output at every step; skips file on failure.

Usage:
    pipeline = IngestionPipeline(settings)
    await pipeline.run("./pdfs/")
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import structlog

from app.core.config import Settings
from app.core.exceptions import (
    ChunkingError,
    EmbeddingError,
    GateValidationError,
    ParsingError,
)
from app.ingestion.chunker import MedicalChunker
from app.ingestion.embedder import MultiVectorEmbedder
from app.ingestion.pdf_parser import PDFParser
from app.ingestion.validators import (
    validate_chunks,
    validate_embeddings,
    validate_parsed_document,
)
from app.schemas.ingest import EmbeddingResult, FileManifestEntry, FileStatus

logger = structlog.get_logger()

MANIFEST_FILENAME = "ingestion_manifest.json"


class IngestionPipeline:
    """Orchestrates PDF ingestion: parse → chunk → embed → (store).

    The pipeline processes all PDFs in a directory.  Each file goes through
    every step with validation gates between them.  If any gate fails,
    the file is marked as FAILED and the pipeline moves on.

    The store step (upserting to Qdrant) is NOT in this class -- it will be
    added in Phase 4 when we build the vector store module.  For now, the
    pipeline returns EmbeddingResult objects that are ready to be stored.
    """

    def __init__(
        self,
        settings: Settings,
        parser: PDFParser,
        chunker: MedicalChunker,
        embedder: MultiVectorEmbedder,
        store_fn=None,
    ) -> None:
        self._settings = settings
        self._parser = parser
        self._chunker = chunker
        self._embedder = embedder
        self._store_fn = store_fn  # Will be set in Phase 4

    async def run(self, pdf_dir: str | Path) -> dict:
        """Process all PDFs in a directory.

        Args:
            pdf_dir: Path to directory containing PDF files.

        Returns:
            Summary dict with counts of completed, failed, and skipped files.
        """
        pdf_dir = Path(pdf_dir)
        if not pdf_dir.is_dir():
            raise FileNotFoundError(f"PDF directory not found: {pdf_dir}")

        pdf_files = sorted(pdf_dir.glob("*.pdf"))
        if not pdf_files:
            logger.warning("no_pdfs_found", directory=str(pdf_dir))
            return {"total": 0, "completed": 0, "failed": 0, "skipped": 0}

        logger.info("pipeline_start", total_files=len(pdf_files), directory=str(pdf_dir))

        # Load or create manifest for resume capability
        manifest_path = pdf_dir / MANIFEST_FILENAME
        manifest = self._load_manifest(manifest_path)

        completed = 0
        failed = 0
        skipped = 0

        for i, pdf_path in enumerate(pdf_files):
            filename = pdf_path.name
            log = logger.bind(file=filename, progress=f"{i + 1}/{len(pdf_files)}")

            # Check if already processed (resume support)
            if filename in manifest and manifest[filename].status == FileStatus.COMPLETED:
                log.info("file_skipped_already_done")
                skipped += 1
                continue

            # Mark as in-progress
            manifest[filename] = FileManifestEntry(
                filename=filename,
                status=FileStatus.PARSING,
                started_at=datetime.utcnow(),
            )

            try:
                result = await self._process_single_file(pdf_path, manifest, log)
                if result is not None:
                    # Store in Qdrant (Phase 4 will provide this function)
                    if self._store_fn:
                        manifest[filename].status = FileStatus.STORING
                        await self._store_fn(result)

                    manifest[filename].status = FileStatus.COMPLETED
                    manifest[filename].completed_at = datetime.utcnow()
                    manifest[filename].chunk_count = result.total_chunks
                    completed += 1
                    log.info("file_completed", chunks=result.total_chunks)
                else:
                    failed += 1

            except Exception as exc:
                manifest[filename].status = FileStatus.FAILED
                manifest[filename].error = str(exc)[:500]
                failed += 1
                log.error("file_failed_unexpected", error=str(exc))

            # Save manifest after each file (resume point)
            self._save_manifest(manifest, manifest_path)

        summary = {
            "total": len(pdf_files),
            "completed": completed,
            "failed": failed,
            "skipped": skipped,
        }
        logger.info("pipeline_complete", **summary)
        return summary

    async def _process_single_file(
        self,
        pdf_path: Path,
        manifest: dict[str, FileManifestEntry],
        log,
    ) -> EmbeddingResult | None:
        """Process one PDF through all pipeline steps with gate validation.

        Returns EmbeddingResult if all gates pass, None if any gate fails.
        """
        filename = pdf_path.name

        # ── Step 1: PARSE ────────────────────────────────────────────
        try:
            manifest[filename].status = FileStatus.PARSING
            parsed_doc = await self._parser.parse(pdf_path)
        except ParsingError as exc:
            manifest[filename].status = FileStatus.FAILED
            manifest[filename].error = f"Parse: {exc}"
            log.error("parse_failed", error=str(exc))
            return None

        # GATE 1: Validate parsed output
        failures = validate_parsed_document(parsed_doc)
        if failures:
            manifest[filename].status = FileStatus.FAILED
            manifest[filename].error = f"Gate1: {'; '.join(failures)}"
            return None

        # ── Step 2: CHUNK ────────────────────────────────────────────
        try:
            manifest[filename].status = FileStatus.CHUNKING
            chunks = self._chunker.chunk(parsed_doc)
        except ChunkingError as exc:
            manifest[filename].status = FileStatus.FAILED
            manifest[filename].error = f"Chunk: {exc}"
            log.error("chunk_failed", error=str(exc))
            return None

        # GATE 2: Validate chunks
        failures = validate_chunks(
            chunks,
            filename,
            min_tokens=self._settings.chunk_min_tokens,
            max_tokens=self._settings.chunk_max_tokens,
        )
        if failures:
            manifest[filename].status = FileStatus.FAILED
            manifest[filename].error = f"Gate2: {'; '.join(failures[:3])}"
            return None

        # ── Step 3: EMBED ────────────────────────────────────────────
        try:
            manifest[filename].status = FileStatus.EMBEDDING
            result = self._embedder.embed(chunks, source_file=filename)
        except EmbeddingError as exc:
            manifest[filename].status = FileStatus.FAILED
            manifest[filename].error = f"Embed: {exc}"
            log.error("embed_failed", error=str(exc))
            return None

        # GATE 3: Validate embeddings
        failures = validate_embeddings(result, self._settings.dense_embedding_dim)
        if failures:
            manifest[filename].status = FileStatus.FAILED
            manifest[filename].error = f"Gate3: {'; '.join(failures[:3])}"
            return None

        return result

    # ── Manifest Persistence ─────────────────────────────────────────

    @staticmethod
    def _load_manifest(path: Path) -> dict[str, FileManifestEntry]:
        """Load the ingestion manifest from disk (for resume)."""
        if not path.exists():
            return {}

        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            return {
                k: FileManifestEntry(**v) for k, v in raw.items()
            }
        except Exception:
            logger.warning("manifest_load_failed", path=str(path))
            return {}

    @staticmethod
    def _save_manifest(manifest: dict[str, FileManifestEntry], path: Path) -> None:
        """Save the manifest to disk as JSON."""
        raw = {k: v.model_dump(mode="json") for k, v in manifest.items()}
        path.write_text(json.dumps(raw, indent=2, default=str), encoding="utf-8")
