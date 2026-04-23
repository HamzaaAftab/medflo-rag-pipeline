"""
Data models for the ingestion pipeline.

These Pydantic models define the exact shape of data flowing between pipeline
steps.  Each step produces a specific model that the next step consumes:

    PDF file  ─→  ParsedDocument  ─→  List[Chunk]  ─→  EmbeddingResult
              parse()            chunk()           embed()

Using explicit models instead of raw dicts gives us:
  - Validation: wrong data shape → immediate clear error
  - Autocomplete: IDE knows what fields are available
  - Documentation: each field has a description
  - Serialization: can save/load intermediate results as JSON
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field


# ── Enums ────────────────────────────────────────────────────────────


class ChunkType(str, Enum):
    """What kind of content this chunk contains.

    We track this because different chunk types need different handling:
    - TEXT:  normal prose, can be semantically chunked
    - TABLE: must NEVER be split, always kept as one chunk
    - IMAGE: has an associated image file, needs multimodal embedding
    """

    TEXT = "text"
    TABLE = "table"
    IMAGE = "image"


# ── Parser Output ───────────────────────────────────────────────────


class ParsedPage(BaseModel):
    """One page extracted from a PDF."""

    page_number: int
    text: str = ""
    tables: list[str] = Field(
        default_factory=list,
        description="Tables extracted as Markdown strings (e.g. '| Col1 | Col2 |\\n|---|---|')",
    )
    images: list[str] = Field(
        default_factory=list,
        description="Image references (file paths or base64 strings)",
    )


class ParsedDocument(BaseModel):
    """Complete output of parsing one PDF file.

    This is what GATE 1 validates before passing to the chunker.
    """

    source_file: str = Field(description="Original PDF filename")
    total_pages: int
    pages: list[ParsedPage]
    full_text: str = Field(description="All pages concatenated as Markdown")
    all_tables: list[str] = Field(
        default_factory=list,
        description="All tables across all pages",
    )
    all_images: list[str] = Field(
        default_factory=list,
        description="All image references across all pages",
    )
    parsed_at: datetime = Field(default_factory=datetime.utcnow)


# ── Chunker Output ──────────────────────────────────────────────────


class ChunkMetadata(BaseModel):
    """Metadata attached to every chunk -- used for filtering and citations."""

    source_file: str
    page_number: int
    section_title: str = ""
    chunk_type: ChunkType = ChunkType.TEXT
    chunk_index: int = Field(description="Position of this chunk within the document")
    token_count: int = 0


class Chunk(BaseModel):
    """One piece of the document, ready for embedding.

    This is the fundamental unit of our RAG system.  Each chunk becomes
    one "point" in the vector database.  When a user asks a question,
    we search for the most relevant chunks and feed them to the LLM.

    A good chunk is:
    - Self-contained: makes sense on its own without surrounding context
    - Right-sized: 100-600 tokens (too small = no context, too big = noise)
    - Typed: we know if it's text, a table, or an image reference
    """

    content: str = Field(description="The actual text content of this chunk")
    metadata: ChunkMetadata


# ── Embedder Output ─────────────────────────────────────────────────


class SparseVector(BaseModel):
    """BM25 sparse vector representation.

    Unlike dense vectors (fixed-length array of floats), sparse vectors
    only store non-zero values.  For example, if our vocabulary has 50,000
    words and this chunk contains 20 unique words, we store 20 (index, value)
    pairs instead of 50,000 floats.

    indices: positions in the vocabulary where this chunk has non-zero values
    values:  the BM25 score at each position
    """

    indices: list[int]
    values: list[float]


class ChunkEmbedding(BaseModel):
    """All embedding vectors for a single chunk.

    Each chunk gets up to 3 types of embeddings:
    - dense:      always present, used for semantic search
    - sparse:     always present, used for keyword search
    - multimodal: only for IMAGE chunks, used for visual search
    """

    chunk: Chunk
    dense_vector: list[float]
    sparse_vector: SparseVector
    multimodal_vector: list[float] | None = None


class EmbeddingResult(BaseModel):
    """Output of embedding all chunks from one document.

    This is what GATE 3 validates before upserting to Qdrant.
    """

    source_file: str
    embeddings: list[ChunkEmbedding]
    dense_dim: int = Field(description="Dimensionality of dense vectors (e.g. 2048)")
    total_chunks: int


# ── Pipeline Status ─────────────────────────────────────────────────


class FileStatus(str, Enum):
    """Tracks processing state of each PDF in the ingestion manifest."""

    PENDING = "pending"
    PARSING = "parsing"
    CHUNKING = "chunking"
    EMBEDDING = "embedding"
    STORING = "storing"
    COMPLETED = "completed"
    FAILED = "failed"


class FileManifestEntry(BaseModel):
    """One entry in the ingestion manifest (tracks progress per file).

    The manifest is saved as JSON after each file, so if the pipeline
    crashes, it can resume from where it left off.
    """

    filename: str
    status: FileStatus = FileStatus.PENDING
    chunk_count: int = 0
    error: str | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None
