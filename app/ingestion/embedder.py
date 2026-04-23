"""
Multi-vector embedding module.

Generates THREE types of embeddings for each chunk:

1. **Dense (NVIDIA/OpenAI)** -- semantic meaning vectors
   "heart attack" and "myocardial infarction" produce similar vectors.

2. **Sparse (BM25 via fastembed)** -- exact keyword vectors
   "Metformin 500mg" matches ONLY that exact term.

3. **Multimodal (NVIDIA VLM)** -- vision+language vectors
   Only for IMAGE-type chunks.  Allows searching for visual content
   like charts and X-rays embedded in PDFs.

The embedder processes chunks in batches for efficiency -- sending 50
chunks to the API at once is much faster than 50 individual calls.

Pipeline position:
    List[Chunk] (GATE 2) ──→ THIS ──→ EmbeddingResult (GATE 3)
"""

from __future__ import annotations

import structlog
from langchain_core.embeddings import Embeddings

from app.core.config import Settings
from app.core.exceptions import EmbeddingError
from app.schemas.ingest import (
    Chunk,
    ChunkEmbedding,
    ChunkType,
    EmbeddingResult,
    SparseVector,
)

logger = structlog.get_logger()

# How many chunks to send in one API call.  Too many = memory issues.
# Too few = slow due to HTTP overhead.  50 is a good default.
_BATCH_SIZE = 50


class MultiVectorEmbedder:
    """Generates dense + sparse + multimodal embeddings for document chunks.

    Usage:
        embedder = MultiVectorEmbedder(settings, dense_model, sparse_model)
        result = embedder.embed(chunks, source_file="report.pdf")
    """

    def __init__(
        self,
        settings: Settings,
        dense_embedder: Embeddings,
        sparse_embedder,
        multimodal_embedder: Embeddings | None = None,
    ) -> None:
        self._settings = settings
        self._dense = dense_embedder
        self._sparse = sparse_embedder
        self._multimodal = multimodal_embedder

        logger.info(
            "embedder_init",
            dense_model=settings.dense_embedding_model,
            dense_dim=settings.dense_embedding_dim,
            has_multimodal=multimodal_embedder is not None,
        )

    def embed(self, chunks: list[Chunk], source_file: str) -> EmbeddingResult:
        """Generate all embedding types for a list of chunks.

        This is the main entry point.  It:
        1. Generates dense embeddings (batch API call)
        2. Generates sparse embeddings (local BM25)
        3. Generates multimodal embeddings for image chunks only
        4. Packages everything into an EmbeddingResult

        Args:
            chunks: List of Chunk objects from the chunker (GATE 2 passed).
            source_file: Name of the source PDF (for logging/tracking).

        Returns:
            EmbeddingResult with all embeddings, ready for GATE 3 validation.
        """
        log = logger.bind(file=source_file, total_chunks=len(chunks))
        log.info("embedding_start")

        if not chunks:
            raise EmbeddingError("No chunks to embed", detail={"file": source_file})

        texts = [c.content for c in chunks]

        # Step 1: Dense embeddings (semantic meaning)
        log.info("dense_embedding_start")
        dense_vectors = self._embed_dense(texts)
        log.info("dense_embedding_done", count=len(dense_vectors))

        # Step 2: Sparse embeddings (keyword matching via BM25)
        log.info("sparse_embedding_start")
        sparse_vectors = self._embed_sparse(texts)
        log.info("sparse_embedding_done", count=len(sparse_vectors))

        # Step 3: Multimodal embeddings (only for image chunks)
        multimodal_map = self._embed_multimodal(chunks)
        if multimodal_map:
            log.info("multimodal_embedding_done", count=len(multimodal_map))

        # Package results
        embeddings: list[ChunkEmbedding] = []
        for i, chunk in enumerate(chunks):
            embeddings.append(ChunkEmbedding(
                chunk=chunk,
                dense_vector=dense_vectors[i],
                sparse_vector=sparse_vectors[i],
                multimodal_vector=multimodal_map.get(i),
            ))

        result = EmbeddingResult(
            source_file=source_file,
            embeddings=embeddings,
            dense_dim=self._settings.dense_embedding_dim,
            total_chunks=len(chunks),
        )

        log.info("embedding_complete", total=len(embeddings))
        return result

    # ── Dense Embeddings ─────────────────────────────────────────────

    def _embed_dense(self, texts: list[str]) -> list[list[float]]:
        """Generate dense embeddings in batches.

        Dense embeddings capture SEMANTIC MEANING.  Two texts about the same
        topic will have similar vectors even if they use different words.

        "The patient has high blood sugar" and "Elevated glucose levels noted"
        → similar vectors because they mean the same thing.
        """
        all_vectors: list[list[float]] = []

        for batch_start in range(0, len(texts), _BATCH_SIZE):
            batch = texts[batch_start : batch_start + _BATCH_SIZE]
            try:
                vectors = self._dense.embed_documents(batch)
                all_vectors.extend(vectors)
            except Exception as exc:
                raise EmbeddingError(
                    f"Dense embedding failed at batch {batch_start // _BATCH_SIZE}",
                    detail={"batch_start": batch_start, "batch_size": len(batch)},
                ) from exc

        return all_vectors

    # ── Sparse Embeddings (BM25) ─────────────────────────────────────

    def _embed_sparse(self, texts: list[str]) -> list[SparseVector]:
        """Generate BM25 sparse embeddings.

        Sparse embeddings capture EXACT KEYWORDS.  They work like a search
        engine index -- matching on specific terms, not meaning.

        "Metformin 500mg" → only matches documents containing "Metformin" and "500mg"
        (not "diabetes medication" or "blood sugar pill")

        This runs LOCALLY using fastembed -- no API call needed, very fast.
        """
        sparse_results: list[SparseVector] = []

        try:
            raw_embeddings = list(self._sparse.embed(texts))
            for emb in raw_embeddings:
                sparse_results.append(SparseVector(
                    indices=emb.indices.tolist(),
                    values=emb.values.tolist(),
                ))
        except Exception as exc:
            raise EmbeddingError(
                "Sparse (BM25) embedding failed",
                detail={"count": len(texts)},
            ) from exc

        return sparse_results

    # ── Multimodal Embeddings ────────────────────────────────────────

    def _embed_multimodal(self, chunks: list[Chunk]) -> dict[int, list[float]]:
        """Generate multimodal embeddings for IMAGE chunks only.

        Multimodal embeddings map text AND images into the SAME vector space.
        This means a text query like "blood sugar trend" can find a chart
        image showing glucose levels over time.

        We only do this for chunks marked as ChunkType.IMAGE to save cost --
        text chunks don't need visual embeddings.

        Returns:
            Dict mapping chunk index → multimodal vector (only for image chunks).
        """
        if not self._multimodal:
            return {}

        image_indices = [
            i for i, c in enumerate(chunks) if c.metadata.chunk_type == ChunkType.IMAGE
        ]

        if not image_indices:
            return {}

        image_texts = [chunks[i].content for i in image_indices]

        try:
            vectors = self._multimodal.embed_documents(image_texts)
            return dict(zip(image_indices, vectors))
        except Exception as exc:
            logger.warning("multimodal_embedding_failed", error=str(exc))
            return {}
