"""Test the full Parse → GATE 1 → Chunk → GATE 2 pipeline with a real PDF."""

import asyncio
import sys

from app.core.config import get_settings
from app.ingestion.chunker import MedicalChunker
from app.ingestion.pdf_parser import PDFParser
from app.ingestion.validators import (
    count_tokens,
    validate_chunks,
    validate_parsed_document,
)


async def main():
    pdf_path = sys.argv[1] if len(sys.argv) > 1 else "test_pdfs/92e20734-d523-40fd-bb9e-a3977d397e54.pdf"
    settings = get_settings()

    # ── Step 1: Parse PDF ────────────────────────────────────────────
    print("=" * 70)
    print(f"STEP 1: PARSING  --  {pdf_path}")
    print("=" * 70)
    parser = PDFParser(settings)
    doc = await parser.parse(pdf_path)

    print(f"  Source:      {doc.source_file}")
    print(f"  Pages:       {doc.total_pages}")
    print(f"  Text length: {len(doc.full_text):,} chars")
    print(f"  Tables:      {len(doc.all_tables)}")
    print(f"  Images:      {len(doc.all_images)}")

    # Show first 500 chars of extracted text
    print(f"\n  --- First 500 chars of extracted text ---")
    print(f"  {doc.full_text[:500]}")
    print(f"  ---")

    # Show tables if any
    if doc.all_tables:
        print(f"\n  --- Tables detected ({len(doc.all_tables)}) ---")
        for i, t in enumerate(doc.all_tables[:3]):
            preview = t[:200].replace("\n", " | ")
            print(f"  Table {i}: {preview}...")
        print(f"  ---")

    # ── GATE 1 ───────────────────────────────────────────────────────
    print("\n" + "-" * 70)
    print("GATE 1: Validating parsed document...")
    failures = validate_parsed_document(doc)
    if failures:
        print(f"  FAILED: {failures}")
        return
    print("  PASSED!")

    # ── Step 2: Chunk ────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("STEP 2: CHUNKING")
    print("=" * 70)
    chunker = MedicalChunker(settings)
    chunks = chunker.chunk(doc)

    print(f"\n  Total chunks: {len(chunks)}")
    print()
    for i, c in enumerate(chunks):
        tokens = count_tokens(c.content)
        ctype = c.metadata.chunk_type.value.upper()
        section = c.metadata.section_title or "(root)"
        preview = c.content[:120].replace("\n", " ").strip()
        print(f"  [{i:02d}] {ctype:6s} | {tokens:4d} tokens | page {c.metadata.page_number} | {section}")
        print(f"       {preview}...")
        print()

    # ── GATE 2 ───────────────────────────────────────────────────────
    print("-" * 70)
    print("GATE 2: Validating chunks...")
    failures = validate_chunks(chunks, doc.source_file, min_tokens=30, max_tokens=600)
    if failures:
        print(f"  WARNINGS ({len(failures)}):")
        for f in failures:
            print(f"    - {f}")
    else:
        print("  PASSED!")

    # ── Summary ──────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    text_chunks = sum(1 for c in chunks if c.metadata.chunk_type.value == "text")
    table_chunks = sum(1 for c in chunks if c.metadata.chunk_type.value == "table")
    total_tokens = sum(count_tokens(c.content) for c in chunks)
    print(f"  Parser used:  {'LlamaParse' if settings.llama_cloud_api_key else 'PyMuPDF'}")
    print(f"  Text chunks:  {text_chunks}")
    print(f"  Table chunks: {table_chunks}")
    print(f"  Total tokens: {total_tokens:,}")
    print(f"  Avg tokens:   {total_tokens // max(len(chunks), 1)}")


if __name__ == "__main__":
    asyncio.run(main())
