"""End-to-end test: PDF → Parse → GATE 1 → Chunk → GATE 2."""

import asyncio

from app.core.config import get_settings
from app.ingestion.chunker import MedicalChunker
from app.ingestion.pdf_parser import PDFParser
from app.ingestion.validators import (
    count_tokens,
    validate_chunks,
    validate_parsed_document,
)


async def main():
    settings = get_settings()

    # ── Step 1: Parse PDF ────────────────────────────────────────────
    print("=" * 60)
    print("STEP 1: PARSING PDF")
    print("=" * 60)
    parser = PDFParser(settings)
    doc = await parser.parse("test_pdfs/patient_ahmed_discharge.pdf")

    print(f"  Source: {doc.source_file}")
    print(f"  Pages: {doc.total_pages}")
    print(f"  Text length: {len(doc.full_text)} chars")
    print(f"  Tables found: {len(doc.all_tables)}")
    print(f"  Images found: {len(doc.all_images)}")

    # ── GATE 1 ───────────────────────────────────────────────────────
    print("\n" + "-" * 60)
    print("GATE 1: Validating parsed document...")
    failures = validate_parsed_document(doc)
    if failures:
        print(f"  FAILED: {failures}")
        return
    print("  PASSED!")

    # ── Step 2: Chunk ────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 2: CHUNKING")
    print("=" * 60)
    chunker = MedicalChunker(settings)
    chunks = chunker.chunk(doc)

    print(f"\n  Total chunks: {len(chunks)}")
    for i, c in enumerate(chunks):
        tokens = count_tokens(c.content)
        ctype = c.metadata.chunk_type.value.upper()
        section = c.metadata.section_title or "(root)"
        print(f"\n  Chunk {i}: [{ctype}] {tokens} tokens | page {c.metadata.page_number} | section: {section}")
        preview = c.content[:150].replace("\n", " ").strip()
        print(f"    > {preview}...")

    # ── GATE 2 ───────────────────────────────────────────────────────
    print("\n" + "-" * 60)
    print("GATE 2: Validating chunks...")
    failures = validate_chunks(chunks, doc.source_file, min_tokens=30, max_tokens=600)
    if failures:
        print(f"  FAILED: {failures}")
        return
    print("  PASSED!")

    # ── Summary ──────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("PHASE 3 GATE: PARSE + CHUNK PIPELINE PASSED")
    print("=" * 60)
    text_chunks = sum(1 for c in chunks if c.metadata.chunk_type.value == "text")
    table_chunks = sum(1 for c in chunks if c.metadata.chunk_type.value == "table")
    total_tokens = sum(count_tokens(c.content) for c in chunks)
    print(f"  Text chunks:  {text_chunks}")
    print(f"  Table chunks: {table_chunks}")
    print(f"  Total tokens: {total_tokens}")
    print(f"  Avg tokens:   {total_tokens // len(chunks)}")
    print()
    print("  Next: Phase 3c (Embedding) requires API keys.")
    print("  Next: Phase 4 (Qdrant Store) requires Docker.")


if __name__ == "__main__":
    asyncio.run(main())
