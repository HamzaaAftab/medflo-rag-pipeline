"""
Qdrant vector store module -- stores and searches document embeddings.

This module handles the "L" (Load) in our ETL pipeline:

    EmbeddingResult (GATE 3) ──→ THIS ──→ Qdrant Collection

Key concepts:

1. **Named Vectors**: Each point in Qdrant has MULTIPLE named vectors:
   - "dense"  → 2048-dim float vector (semantic meaning)
   - "sparse" → variable-length sparse vector (BM25 keywords)
   These live on the SAME point, enabling hybrid search.

2. **Hybrid Search**: Query simultaneously with dense AND sparse vectors,
   then fuse results using Reciprocal Rank Fusion (RRF).
   - Dense finds "heart attack" when you search "myocardial infarction"
   - Sparse finds exact matches like "Troponin I 2.5 ng/mL"
   - RRF combines both rankings into one final ranking

3. **Payload Storage**: Each point also stores metadata (source file,
   page number, section title, chunk text) as a JSON payload.
   This lets us return full context without a separate database lookup.

Usage:
    store = QdrantStore(settings)
    await store.ensure_collection()
    await store.upsert(embedding_result)
    results = await store.hybrid_search(dense_vector, sparse_vector, limit=10)
"""

from __future__ import annotations

import uuid

import structlog
from qdrant_client import QdrantClient, models

from app.core.config import Settings
from app.core.exceptions import VectorStoreError
from app.schemas.ingest import EmbeddingResult

logger = structlog.get_logger()


class QdrantStore:
    """Manages the Qdrant collection for medical document chunks.

    Handles collection creation, upserting embeddings, and hybrid search.
    Works with both local (Docker) and cloud Qdrant instances.
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._collection = settings.qdrant_collection
        self._dense_dim = settings.dense_embedding_dim

        self._client = QdrantClient(
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key if settings.qdrant_api_key else None,
            timeout=60,
        )

        logger.info(
            "qdrant_store_init",
            url=settings.qdrant_url,
            collection=self._collection,
            is_cloud="cloud.qdrant.io" in settings.qdrant_url,
        )

    def ensure_collection(self) -> None:
        """Create the collection if it doesn't exist.

        The collection has TWO named vector spaces:
        - "dense": for semantic similarity (NVIDIA embeddings)
        - "sparse": for keyword matching (BM25)

        Named vectors allow hybrid search -- querying both spaces
        in a single request and fusing the results.
        """
        existing = [c.name for c in self._client.get_collections().collections]

        if self._collection in existing:
            logger.info("collection_exists", name=self._collection)
            return

        self._client.create_collection(
            collection_name=self._collection,
            vectors_config={
                "dense": models.VectorParams(
                    size=self._dense_dim,
                    distance=models.Distance.COSINE,
                ),
            },
            sparse_vectors_config={
                "sparse": models.SparseVectorParams(
                    modifier=models.Modifier.IDF,
                ),
            },
        )

        # Create payload indices for filtering
        self._client.create_payload_index(
            collection_name=self._collection,
            field_name="source_file",
            field_schema=models.PayloadSchemaType.KEYWORD,
        )
        self._client.create_payload_index(
            collection_name=self._collection,
            field_name="chunk_type",
            field_schema=models.PayloadSchemaType.KEYWORD,
        )

        logger.info(
            "collection_created",
            name=self._collection,
            dense_dim=self._dense_dim,
        )

    def upsert(self, result: EmbeddingResult) -> int:
        """Store embeddings in Qdrant.

        Each chunk becomes a "point" with:
        - id: unique UUID
        - vectors: {"dense": [...], "sparse": {indices: [...], values: [...]}}
        - payload: {content, source_file, page_number, section_title, chunk_type}

        Args:
            result: EmbeddingResult from the embedder (GATE 3 passed).

        Returns:
            Number of points upserted.
        """
        log = logger.bind(file=result.source_file, chunks=result.total_chunks)
        log.info("upsert_start")

        points: list[models.PointStruct] = []

        for emb in result.embeddings:
            point_id = str(uuid.uuid4())

            vectors: dict = {
                "dense": emb.dense_vector,
            }

            sparse_vectors: dict = {}
            if emb.sparse_vector and emb.sparse_vector.indices:
                sparse_vectors["sparse"] = models.SparseVector(
                    indices=emb.sparse_vector.indices,
                    values=emb.sparse_vector.values,
                )

            payload = {
                "content": emb.chunk.content,
                "source_file": emb.chunk.metadata.source_file,
                "page_number": emb.chunk.metadata.page_number,
                "section_title": emb.chunk.metadata.section_title or "",
                "chunk_type": emb.chunk.metadata.chunk_type.value,
                "chunk_index": emb.chunk.metadata.chunk_index,
                "token_count": emb.chunk.metadata.token_count,
            }

            points.append(models.PointStruct(
                id=point_id,
                vector=vectors,
                payload=payload,
            ))

            if sparse_vectors:
                points[-1].vector.update(sparse_vectors)

        try:
            # Upsert in batches of 100 to avoid timeouts
            batch_size = 100
            for i in range(0, len(points), batch_size):
                batch = points[i : i + batch_size]
                self._client.upsert(
                    collection_name=self._collection,
                    points=batch,
                )
        except Exception as exc:
            raise VectorStoreError(
                f"Upsert failed for {result.source_file}",
                detail={"file": result.source_file, "error": str(exc)},
            ) from exc

        log.info("upsert_complete", points=len(points))
        return len(points)

    def hybrid_search(
        self,
        dense_vector: list[float],
        sparse_vector: dict | None = None,
        limit: int = 10,
        source_file: str | None = None,
    ) -> list[dict]:
        """Search using both dense and sparse vectors with RRF fusion.

        Hybrid search works in 3 steps:
        1. Dense search: finds semantically similar chunks
        2. Sparse search: finds keyword-matching chunks
        3. RRF fusion: combines both rankings into one

        Args:
            dense_vector: Query embedding from the dense model.
            sparse_vector: Optional BM25 sparse vector for keyword matching.
            limit: Max number of results to return.
            source_file: Optional filter to search within one file only.

        Returns:
            List of dicts with keys: content, source_file, page_number,
            section_title, chunk_type, score.
        """
        query_filter = None
        if source_file:
            query_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="source_file",
                        match=models.MatchValue(value=source_file),
                    )
                ]
            )

        prefetch_queries = [
            models.Prefetch(
                query=dense_vector,
                using="dense",
                limit=limit * 2,
                filter=query_filter,
            ),
        ]

        if sparse_vector and sparse_vector.get("indices"):
            prefetch_queries.append(
                models.Prefetch(
                    query=models.SparseVector(
                        indices=sparse_vector["indices"],
                        values=sparse_vector["values"],
                    ),
                    using="sparse",
                    limit=limit * 2,
                    filter=query_filter,
                ),
            )

        results = self._client.query_points(
            collection_name=self._collection,
            prefetch=prefetch_queries,
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
        )

        return [
            {
                "content": point.payload.get("content", ""),
                "source_file": point.payload.get("source_file", ""),
                "page_number": point.payload.get("page_number", 0),
                "section_title": point.payload.get("section_title", ""),
                "chunk_type": point.payload.get("chunk_type", ""),
                "score": point.score,
            }
            for point in results.points
        ]

    def get_collection_info(self) -> dict:
        """Get collection stats (point count, status, etc.)."""
        info = self._client.get_collection(self._collection)
        return {
            "name": self._collection,
            "points": info.points_count,
            "status": info.status.value,
        }

    def delete_collection(self) -> None:
        """Delete the entire collection. Use with caution!"""
        self._client.delete_collection(self._collection)
        logger.warning("collection_deleted", name=self._collection)
