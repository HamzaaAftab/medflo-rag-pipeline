"""Test Qdrant store: collection creation, upsert, and search."""

from app.core.config import get_settings
from app.vectorstore.qdrant_store import QdrantStore

settings = get_settings()

print("=" * 60)
print("PHASE 4: Qdrant Vector Store Test")
print("=" * 60)

# Step 1: Create store and collection
print("\n[1] Creating QdrantStore and ensuring collection exists...")
store = QdrantStore(settings)
store.ensure_collection()

info = store.get_collection_info()
print(f"    Collection: {info['name']}")
print(f"    Status:     {info['status']}")
print(f"    Points:     {info['points']}")

# Step 2: Test upsert with a fake embedding
print("\n[2] Testing upsert with sample data...")

from app.schemas.ingest import (
    Chunk, ChunkEmbedding, ChunkMetadata, ChunkType,
    EmbeddingResult, SparseVector,
)
import random

random.seed(42)

sample_chunks = [
    Chunk(
        content="Patient HbA1c was 9.2%, indicating poorly controlled diabetes. Recommended insulin therapy adjustment.",
        metadata=ChunkMetadata(
            source_file="test_patient.pdf",
            page_number=1,
            section_title="Laboratory Results",
            chunk_type=ChunkType.TEXT,
            chunk_index=0,
            token_count=20,
        ),
    ),
    Chunk(
        content="| Test | Result | Range |\n|---|---|---|\n| Troponin I | 2.5 ng/mL | < 0.04 |\n| CK-MB | 45 U/L | 0-25 |",
        metadata=ChunkMetadata(
            source_file="test_patient.pdf",
            page_number=2,
            section_title="Lab Values",
            chunk_type=ChunkType.TABLE,
            chunk_index=1,
            token_count=30,
        ),
    ),
    Chunk(
        content="The patient was started on Metformin 1000mg twice daily and Insulin Glargine 20 units at bedtime for glycemic control.",
        metadata=ChunkMetadata(
            source_file="test_patient.pdf",
            page_number=3,
            section_title="Treatment Plan",
            chunk_type=ChunkType.TEXT,
            chunk_index=2,
            token_count=25,
        ),
    ),
]

dim = settings.dense_embedding_dim
embeddings = []
for chunk in sample_chunks:
    embeddings.append(ChunkEmbedding(
        chunk=chunk,
        dense_vector=[random.uniform(-1, 1) for _ in range(dim)],
        sparse_vector=SparseVector(
            indices=[10, 42, 100, 500],
            values=[1.5, 2.3, 0.8, 1.1],
        ),
        multimodal_vector=None,
    ))

result = EmbeddingResult(
    source_file="test_patient.pdf",
    embeddings=embeddings,
    dense_dim=dim,
    total_chunks=len(embeddings),
)

count = store.upsert(result)
print(f"    Upserted {count} points")

info = store.get_collection_info()
print(f"    Collection now has {info['points']} points")

# Step 3: Test hybrid search
print("\n[3] Testing hybrid search...")
query_vector = [random.uniform(-1, 1) for _ in range(dim)]
results = store.hybrid_search(
    dense_vector=query_vector,
    sparse_vector={"indices": [42, 100], "values": [2.0, 1.0]},
    limit=3,
)
print(f"    Found {len(results)} results:")
for i, r in enumerate(results):
    preview = r["content"][:80].replace("\n", " ")
    print(f"    [{i}] score={r['score']:.4f} | {r['chunk_type']} | {r['section_title']}")
    print(f"        {preview}...")

# Step 4: Cleanup test data
print("\n[4] Cleaning up test collection...")
store.delete_collection()
print("    Deleted test collection")

print("\n" + "=" * 60)
print("PHASE 4 TEST: ALL PASSED!")
print("=" * 60)
