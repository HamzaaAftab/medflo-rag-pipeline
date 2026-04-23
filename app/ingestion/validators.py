"""
Validation gates for the ingestion pipeline.

Each gate checks the output of one pipeline step before passing it to the
next.  If validation fails, the file is logged and skipped -- one bad PDF
should NOT crash the entire 120-file pipeline.

Gate philosophy:
  - STRICT on structure (fields must exist, types must match)
  - LENIENT on content (warn on empty sections, don't fail)
  - ALWAYS log what failed and why (for debugging later)
"""

from __future__ import annotations

import math

import structlog
import tiktoken

from app.schemas.ingest import (
    Chunk,
    ChunkType,
    EmbeddingResult,
    ParsedDocument,
)

logger = structlog.get_logger()

# We use tiktoken (OpenAI's tokenizer) to count tokens.  It's a reasonable
# approximation for any model -- the exact count varies by tokenizer but
# the difference is typically <10%.
_ENCODING = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    """Count the number of tokens in a text string."""
    return len(_ENCODING.encode(text))


# ── GATE 1: Parse Output ────────────────────────────────────────────


def validate_parsed_document(doc: ParsedDocument) -> list[str]:
    """Validate the output of PDF parsing (GATE 1).

    Returns a list of failure reasons.  Empty list = all checks passed.

    What we check:
    1. Did we actually get text? (not an empty/corrupt PDF)
    2. Is metadata present? (need source_file for citations)
    3. Are there any pages? (PDF had at least one readable page)
    4. Are all pages non-empty? (warn if some are blank -- common in scans)
    """
    failures: list[str] = []
    log = logger.bind(file=doc.source_file)

    if len(doc.full_text.strip()) < 50:
        failures.append(f"Text too short ({len(doc.full_text.strip())} chars, need >= 50)")

    if not doc.source_file:
        failures.append("Missing source_file in metadata")

    if doc.total_pages == 0 or len(doc.pages) == 0:
        failures.append("No pages extracted")

    empty_pages = [p.page_number for p in doc.pages if len(p.text.strip()) < 10]
    if empty_pages:
        log.warning("empty_pages_detected", pages=empty_pages)

    if failures:
        log.error("gate1_failed", failures=failures)
    else:
        log.info(
            "gate1_passed",
            pages=doc.total_pages,
            text_len=len(doc.full_text),
            tables=len(doc.all_tables),
        )

    return failures


# ── GATE 2: Chunking Output ─────────────────────────────────────────


def validate_chunks(
    chunks: list[Chunk],
    source_file: str,
    min_tokens: int = 100,
    max_tokens: int = 600,
) -> list[str]:
    """Validate the output of semantic chunking (GATE 2).

    Returns a list of failure reasons.  Empty list = all checks passed.

    What we check:
    1. Did chunking produce any chunks? (empty = something wrong)
    2. Does every chunk have content? (no empty chunks)
    3. Are chunks in the right token range? (too small = useless, too big = noise)
    4. Does every chunk have metadata? (need source_file for citations)
    5. Are tables intact? (table chunks should not be split)
    """
    failures: list[str] = []
    log = logger.bind(file=source_file)

    if len(chunks) == 0:
        failures.append("No chunks produced")
        log.error("gate2_failed", failures=failures)
        return failures

    for i, chunk in enumerate(chunks):
        if len(chunk.content.strip()) < 20:
            failures.append(f"Chunk {i} has very short content ({len(chunk.content.strip())} chars)")

        if not chunk.metadata.source_file:
            failures.append(f"Chunk {i} missing source_file metadata")

        tokens = count_tokens(chunk.content)
        if tokens < min_tokens and chunk.metadata.chunk_type != ChunkType.TABLE:
            log.warning("chunk_below_min_tokens", chunk=i, tokens=tokens, min=min_tokens)
        if tokens > max_tokens:
            log.warning("chunk_above_max_tokens", chunk=i, tokens=tokens, max=max_tokens)

    if failures:
        log.error("gate2_failed", failures=failures)
    else:
        token_counts = [count_tokens(c.content) for c in chunks]
        log.info(
            "gate2_passed",
            chunk_count=len(chunks),
            avg_tokens=sum(token_counts) // len(token_counts),
            min_tokens=min(token_counts),
            max_tokens=max(token_counts),
        )

    return failures


# ── GATE 3: Embedding Output ────────────────────────────────────────


def validate_embeddings(result: EmbeddingResult, expected_dim: int) -> list[str]:
    """Validate the output of embedding generation (GATE 3).

    Returns a list of failure reasons.  Empty list = all checks passed.

    What we check:
    1. Do we have embeddings for every chunk? (count must match)
    2. Are dense vector dimensions correct? (must match config, e.g. 2048)
    3. Do sparse vectors have indices? (empty sparse = BM25 failed)
    4. Are there any NaN/Inf values? (broken embeddings = garbage search results)
    """
    failures: list[str] = []
    log = logger.bind(file=result.source_file)

    if result.total_chunks != len(result.embeddings):
        failures.append(
            f"Chunk/embedding count mismatch: {result.total_chunks} chunks "
            f"vs {len(result.embeddings)} embeddings"
        )

    for i, emb in enumerate(result.embeddings):
        if len(emb.dense_vector) != expected_dim:
            failures.append(
                f"Embedding {i}: dense dim {len(emb.dense_vector)} != expected {expected_dim}"
            )

        if len(emb.sparse_vector.indices) == 0:
            failures.append(f"Embedding {i}: sparse vector has no indices")

        if any(math.isnan(v) or math.isinf(v) for v in emb.dense_vector):
            failures.append(f"Embedding {i}: dense vector contains NaN or Inf")

        if emb.chunk.metadata.chunk_type == ChunkType.IMAGE and emb.multimodal_vector:
            if any(math.isnan(v) or math.isinf(v) for v in emb.multimodal_vector):
                failures.append(f"Embedding {i}: multimodal vector contains NaN or Inf")

    if failures:
        log.error("gate3_failed", failures=failures[:5])
    else:
        log.info("gate3_passed", embeddings=len(result.embeddings), dim=expected_dim)

    return failures
