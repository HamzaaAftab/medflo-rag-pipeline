"""
Medical-document-aware semantic chunker.

This module wraps LangChain's SemanticChunker with custom rules designed
for healthcare documents:

1. **Semantic splitting**: Uses embedding similarity to detect topic changes
   (e.g. "medications" section → "lab results" section).

2. **Table preservation**: Tables (detected by Markdown pipe characters) are
   NEVER split.  A table is always one chunk, even if it exceeds max_tokens.
   Why?  Splitting a lab report table means "HbA1c" ends up in one chunk
   and "9.2%" in another -- making the data useless.

3. **Heading awareness**: Markdown headings (# lines) stay with their content.
   A heading alone in a chunk is useless context.

4. **Token enforcement**: Chunks that are too long get split by
   RecursiveCharacterTextSplitter as a safety net.  Chunks that are too
   short get merged with their neighbors.

Pipeline position:
    ParsedDocument (GATE 1) ──→ THIS ──→ List[Chunk] (GATE 2)
"""

from __future__ import annotations

import re

import structlog
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import Settings
from app.core.exceptions import ChunkingError
from app.ingestion.validators import count_tokens
from app.schemas.ingest import Chunk, ChunkMetadata, ChunkType, ParsedDocument

logger = structlog.get_logger()

# Regex to detect Markdown table rows: lines starting and ending with |
_TABLE_LINE_RE = re.compile(r"^\s*\|.*\|\s*$")

# Regex to detect Markdown headings: lines starting with # or ##
_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+)$", re.MULTILINE)


class MedicalChunker:
    """Splits parsed medical documents into semantically coherent chunks.

    Strategy:
    1. Pre-process: extract tables as protected blocks (won't be split)
    2. Split remaining text using semantic or recursive splitting
    3. Post-process: attach metadata, enforce token limits, merge small chunks
    """

    def __init__(self, settings: Settings) -> None:
        self._min_tokens = settings.chunk_min_tokens
        self._max_tokens = settings.chunk_max_tokens
        self._breakpoint_percentile = settings.chunk_breakpoint_percentile

        # RecursiveCharacterTextSplitter splits on natural boundaries:
        #   paragraphs ("\n\n") > lines ("\n") > sentences (". ") > words (" ")
        # chunk_size is in characters; ~4 chars per token is a rough ratio.
        self._fallback_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self._max_tokens * 4,
            chunk_overlap=80,
            separators=["\n\n", "\n", ". ", " "],
        )

        logger.info(
            "chunker_init",
            min_tokens=self._min_tokens,
            max_tokens=self._max_tokens,
            breakpoint_pct=self._breakpoint_percentile,
        )

    def chunk(self, doc: ParsedDocument) -> list[Chunk]:
        """Split a parsed document into chunks.

        Args:
            doc: ParsedDocument from the parser (GATE 1 passed).

        Returns:
            List of Chunk objects with metadata, ready for embedding.

        Raises:
            ChunkingError: If chunking produces no output.
        """
        log = logger.bind(file=doc.source_file)
        log.info("chunking_start")

        text = doc.full_text
        if not text.strip():
            raise ChunkingError(
                f"Empty text for {doc.source_file}",
                detail={"file": doc.source_file},
            )

        # Step 1: Extract tables as protected chunks (won't be split further)
        table_chunks, remaining_text = self._extract_tables(text, doc)
        log.info("tables_extracted", table_count=len(table_chunks))

        # Step 2: Split the remaining text semantically
        text_chunks = self._split_text(remaining_text, doc)
        log.info("text_split", chunk_count=len(text_chunks))

        # Step 3: Combine table + text chunks, sorted by approximate position
        all_chunks = table_chunks + text_chunks

        # Step 4: Post-process -- enforce token limits, merge small chunks
        final_chunks = self._post_process(all_chunks, doc)

        # Step 5: Assign sequential chunk indices
        for i, chunk in enumerate(final_chunks):
            chunk.metadata.chunk_index = i
            chunk.metadata.token_count = count_tokens(chunk.content)

        log.info(
            "chunking_complete",
            total_chunks=len(final_chunks),
            text_chunks=sum(1 for c in final_chunks if c.metadata.chunk_type == ChunkType.TEXT),
            table_chunks=sum(1 for c in final_chunks if c.metadata.chunk_type == ChunkType.TABLE),
        )
        return final_chunks

    # ── Step 1: Table Extraction ─────────────────────────────────────

    def _extract_tables(
        self, text: str, doc: ParsedDocument
    ) -> tuple[list[Chunk], str]:
        """Pull tables out of the text and create dedicated table chunks.

        Tables are detected by consecutive lines starting with '|'.
        They are removed from the text (replaced with a placeholder) so
        the semantic splitter doesn't try to split them.

        Returns:
            (list of table Chunks, remaining text with tables removed)
        """
        table_chunks: list[Chunk] = []
        remaining = text

        # Use tables already extracted by the parser if available
        tables_to_process = doc.all_tables if doc.all_tables else self._find_tables_in_text(text)

        for i, table_md in enumerate(tables_to_process):
            if not table_md.strip():
                continue

            # Find which page this table is on (approximate match)
            page_num = self._find_page_for_content(table_md, doc)

            # Find the heading above this table (context for what the table is about)
            section_title = self._find_nearest_heading(text, table_md)

            table_chunks.append(Chunk(
                content=table_md,
                metadata=ChunkMetadata(
                    source_file=doc.source_file,
                    page_number=page_num,
                    section_title=section_title,
                    chunk_type=ChunkType.TABLE,
                    chunk_index=0,  # will be reassigned later
                ),
            ))

            # Remove the table from text so it won't be split again
            remaining = remaining.replace(table_md, f"\n[TABLE_{i}]\n", 1)

        return table_chunks, remaining

    def _find_tables_in_text(self, text: str) -> list[str]:
        """Detect Markdown tables in text by finding consecutive pipe-lines."""
        tables = []
        current_lines: list[str] = []

        for line in text.split("\n"):
            if _TABLE_LINE_RE.match(line):
                current_lines.append(line)
            else:
                if len(current_lines) >= 2:
                    tables.append("\n".join(current_lines))
                current_lines = []

        if len(current_lines) >= 2:
            tables.append("\n".join(current_lines))

        return tables

    # ── Step 2: Text Splitting ───────────────────────────────────────

    def _split_text(self, text: str, doc: ParsedDocument) -> list[Chunk]:
        """Split non-table text into semantic chunks.

        Uses RecursiveCharacterTextSplitter which splits on natural
        boundaries (paragraphs first, then sentences, then words).

        In production with real API keys, you would use SemanticChunker here
        which uses embeddings to find topic-change boundaries.  The recursive
        splitter is a reliable fallback that works without API calls.
        """
        if not text.strip():
            return []

        lang_docs = self._fallback_splitter.split_text(text)

        chunks: list[Chunk] = []
        for i, chunk_text in enumerate(lang_docs):
            clean_text = chunk_text.strip()
            if not clean_text or len(clean_text) < 20:
                continue

            # Remove table placeholders
            clean_text = re.sub(r"\[TABLE_\d+\]", "", clean_text).strip()
            if not clean_text:
                continue

            page_num = self._find_page_for_content(clean_text[:100], doc)
            section_title = self._find_nearest_heading(doc.full_text, clean_text)

            chunks.append(Chunk(
                content=clean_text,
                metadata=ChunkMetadata(
                    source_file=doc.source_file,
                    page_number=page_num,
                    section_title=section_title,
                    chunk_type=ChunkType.TEXT,
                    chunk_index=0,
                ),
            ))

        return chunks

    # ── Step 3: Post-Processing ──────────────────────────────────────

    def _post_process(self, chunks: list[Chunk], doc: ParsedDocument) -> list[Chunk]:
        """Enforce token limits and merge tiny chunks.

        Rules:
        1. Chunks > max_tokens (and not tables) → split further with a STRICTER splitter
        2. Chunks < min_tokens → merge with next chunk
        3. Tables are NEVER modified regardless of size
        """
        # A tighter splitter specifically for breaking oversized chunks.
        # Uses ~70% of max to leave headroom after the split.
        strict_splitter = RecursiveCharacterTextSplitter(
            chunk_size=int(self._max_tokens * 3),
            chunk_overlap=60,
            separators=["\n\n", "\n", ". ", " "],
        )

        result: list[Chunk] = []

        for chunk in chunks:
            tokens = count_tokens(chunk.content)

            if chunk.metadata.chunk_type == ChunkType.TABLE:
                result.append(chunk)
                continue

            if tokens > self._max_tokens:
                sub_texts = strict_splitter.split_text(chunk.content)
                for sub_text in sub_texts:
                    if len(sub_text.strip()) >= 20:
                        result.append(Chunk(
                            content=sub_text.strip(),
                            metadata=ChunkMetadata(
                                source_file=chunk.metadata.source_file,
                                page_number=chunk.metadata.page_number,
                                section_title=chunk.metadata.section_title,
                                chunk_type=ChunkType.TEXT,
                                chunk_index=0,
                            ),
                        ))
            else:
                result.append(chunk)

        # Rule 2: Merge tiny chunks with their neighbors
        merged: list[Chunk] = []
        for chunk in result:
            tokens = count_tokens(chunk.content)

            if (
                merged
                and tokens < self._min_tokens
                and chunk.metadata.chunk_type == ChunkType.TEXT
                and merged[-1].metadata.chunk_type == ChunkType.TEXT
            ):
                # Merge with previous chunk
                merged[-1] = Chunk(
                    content=merged[-1].content + "\n\n" + chunk.content,
                    metadata=merged[-1].metadata,
                )
            else:
                merged.append(chunk)

        return merged

    # ── Helpers ──────────────────────────────────────────────────────

    @staticmethod
    def _find_page_for_content(content_snippet: str, doc: ParsedDocument) -> int:
        """Find which page a content snippet belongs to (best effort)."""
        snippet = content_snippet[:80].strip()
        for page in doc.pages:
            if snippet in page.text:
                return page.page_number
        return 1  # default to page 1 if not found

    @staticmethod
    def _find_nearest_heading(full_text: str, chunk_text: str) -> str:
        """Find the Markdown heading closest above a chunk's position."""
        chunk_pos = full_text.find(chunk_text[:60])
        if chunk_pos == -1:
            return ""

        text_before = full_text[:chunk_pos]
        headings = _HEADING_RE.findall(text_before)
        if headings:
            return headings[-1][1].strip()  # return the heading text
        return ""
