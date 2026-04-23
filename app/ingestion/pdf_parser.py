"""
PDF parsing module -- extracts structured content from PDF files.

Two parsing strategies are available:

1. **LlamaParse** (production): AI-powered parser that preserves tables as
   Markdown, extracts images, and handles complex layouts.  Requires an API
   key (LLAMA_CLOUD_API_KEY).

2. **PyMuPDF fallback** (development/testing): Basic text extraction when
   LlamaParse is unavailable.  Tables will NOT be preserved as structured
   Markdown -- they'll be flattened to plain text.

The module automatically selects LlamaParse when an API key is present,
falling back to PyMuPDF otherwise.

Usage:
    parser = PDFParser(settings)
    parsed_doc = await parser.parse("path/to/report.pdf")
"""

from __future__ import annotations

import re
from pathlib import Path

import structlog

from app.core.config import Settings
from app.core.exceptions import ParsingError
from app.schemas.ingest import ParsedDocument, ParsedPage

logger = structlog.get_logger()


class PDFParser:
    """Parses PDF files into structured ParsedDocument objects.

    Automatically chooses between LlamaParse (when API key is available)
    and PyMuPDF (fallback for local development without API access).
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._use_llamaparse = bool(settings.llama_cloud_api_key)

        if self._use_llamaparse:
            logger.info("parser_init", strategy="llamaparse")
        else:
            logger.info("parser_init", strategy="pymupdf_fallback")

    async def parse(self, pdf_path: str | Path) -> ParsedDocument:
        """Parse a single PDF file into a structured document.

        Args:
            pdf_path: Path to the PDF file on disk.

        Returns:
            ParsedDocument with pages, text, tables, and image references.

        Raises:
            ParsingError: If parsing fails (file not found, corrupt PDF, API error).
        """
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise ParsingError(
                f"PDF file not found: {pdf_path}",
                detail={"file": str(pdf_path)},
            )

        log = logger.bind(file=pdf_path.name)
        log.info("parse_start")

        try:
            if self._use_llamaparse:
                doc = await self._parse_with_llamaparse(pdf_path, log)
                # If LlamaParse returned empty content, fall back to PyMuPDF
                if not doc.full_text.strip():
                    log.warning("llamaparse_empty_result_falling_back_to_pymupdf")
                    doc = await self._parse_with_pymupdf(pdf_path, log)
            else:
                doc = await self._parse_with_pymupdf(pdf_path, log)
        except ParsingError:
            raise
        except Exception as exc:
            # If LlamaParse crashes, try PyMuPDF as last resort
            if self._use_llamaparse:
                log.warning("llamaparse_failed_falling_back", error=str(exc))
                try:
                    doc = await self._parse_with_pymupdf(pdf_path, log)
                except Exception as fallback_exc:
                    raise ParsingError(
                        f"Both parsers failed for {pdf_path.name}",
                        detail={"llamaparse_error": str(exc), "pymupdf_error": str(fallback_exc)},
                    ) from fallback_exc
            else:
                raise ParsingError(
                    f"Failed to parse {pdf_path.name}: {exc}",
                    detail={"file": str(pdf_path), "error": str(exc)},
                ) from exc

        log.info(
            "parse_complete",
            pages=doc.total_pages,
            tables=len(doc.all_tables),
            images=len(doc.all_images),
            text_length=len(doc.full_text),
        )
        return doc

    # ── LlamaParse Strategy ──────────────────────────────────────────

    async def _parse_with_llamaparse(self, pdf_path: Path, log) -> ParsedDocument:
        """Use LlamaParse for high-quality parsing with table/image support.

        LlamaParse sends the PDF to their API, which uses AI to:
        1. Detect document structure (headings, paragraphs, lists)
        2. Convert tables to Markdown format (preserving rows and columns)
        3. Extract embedded images
        4. Handle multi-column layouts and scanned documents (OCR)
        """
        from llama_parse import LlamaParse

        base_urls = {
            "us": "https://api.cloud.llamaindex.ai",
            "eu": "https://api.cloud.eu.llamaindex.ai",
        }
        base_url = base_urls.get(
            self._settings.llama_cloud_region, base_urls["us"]
        )

        parser = LlamaParse(
            api_key=self._settings.llama_cloud_api_key,
            base_url=base_url,
            result_type="markdown",
            system_prompt=(
                "This is a medical/healthcare document. "
                "Preserve ALL table structures exactly, including lab values, "
                "medication lists, and vital signs. "
                "Keep numerical values and their units together."
            ),
        )

        log.info("llamaparse_parsing")

        documents = await parser.aload_data(str(pdf_path))

        pages: list[ParsedPage] = []
        all_tables: list[str] = []
        full_text_parts: list[str] = []

        for i, doc in enumerate(documents):
            page_text = doc.text
            tables = self._extract_tables_from_markdown(page_text)

            pages.append(ParsedPage(
                page_number=i + 1,
                text=page_text,
                tables=tables,
                images=[],
            ))
            full_text_parts.append(page_text)
            all_tables.extend(tables)

        return ParsedDocument(
            source_file=pdf_path.name,
            total_pages=len(pages),
            pages=pages,
            full_text="\n\n".join(full_text_parts),
            all_tables=all_tables,
            all_images=[],
        )

    # ── PyMuPDF Fallback Strategy ────────────────────────────────────

    async def _parse_with_pymupdf(self, pdf_path: Path, log) -> ParsedDocument:
        """Fallback parser using PyMuPDF for basic text extraction.

        PyMuPDF (fitz) is a fast, local PDF library.  It extracts raw text
        but does NOT understand tables -- table content becomes plain text
        with lost structure.  Good enough for development/testing.

        Why async with a sync library?  PyMuPDF is synchronous, but wrapping
        it here keeps the interface consistent with LlamaParse (which is async).
        In production, you'd use asyncio.to_thread() for true non-blocking.
        """
        import fitz  # PyMuPDF

        log.info("pymupdf_parsing")
        doc = fitz.open(str(pdf_path))

        pages = []
        all_tables = []
        full_text_parts = []

        for page_num in range(len(doc)):
            page = doc[page_num]
            page_text = page.get_text("text")

            # PyMuPDF can also extract tables (basic support since v1.23)
            tables = []
            try:
                page_tables = page.find_tables()
                for table in page_tables:
                    md_table = self._table_to_markdown(table.extract())
                    if md_table:
                        tables.append(md_table)
            except Exception:
                pass  # Table extraction is optional, don't fail on it

            # Extract images (just count them, full extraction needs more work)
            image_list = page.get_images(full=True)
            image_refs = [f"image_p{page_num + 1}_{i}" for i in range(len(image_list))]

            pages.append(ParsedPage(
                page_number=page_num + 1,
                text=page_text,
                tables=tables,
                images=image_refs,
            ))
            full_text_parts.append(page_text)
            all_tables.extend(tables)

        doc.close()

        return ParsedDocument(
            source_file=pdf_path.name,
            total_pages=len(pages),
            pages=pages,
            full_text="\n\n".join(full_text_parts),
            all_tables=all_tables,
            all_images=[],
        )

    # ── Helpers ──────────────────────────────────────────────────────

    @staticmethod
    def _extract_tables_from_markdown(text: str) -> list[str]:
        """Find Markdown tables in parsed text.

        A Markdown table looks like:
            | Col1 | Col2 |
            |------|------|
            | val1 | val2 |

        We detect these by looking for lines starting with '|'.
        Consecutive pipe-lines form one table.
        """
        tables = []
        current_table_lines: list[str] = []

        for line in text.split("\n"):
            stripped = line.strip()
            if stripped.startswith("|") and stripped.endswith("|"):
                current_table_lines.append(stripped)
            else:
                if len(current_table_lines) >= 2:
                    tables.append("\n".join(current_table_lines))
                current_table_lines = []

        # Don't forget the last table if file ends with one
        if len(current_table_lines) >= 2:
            tables.append("\n".join(current_table_lines))

        return tables

    @staticmethod
    def _table_to_markdown(table_data: list[list]) -> str:
        """Convert a 2D list (from PyMuPDF) to a Markdown table string.

        Input:  [["Test", "Result", "Range"], ["HbA1c", "9.2%", "<7%"]]
        Output: "| Test | Result | Range |\\n|---|---|---|\\n| HbA1c | 9.2% | <7% |"
        """
        if not table_data or not table_data[0]:
            return ""

        # Clean cell values
        def clean(cell) -> str:
            return str(cell).strip().replace("|", "\\|") if cell else ""

        header = table_data[0]
        rows = table_data[1:]

        lines = [
            "| " + " | ".join(clean(c) for c in header) + " |",
            "| " + " | ".join("---" for _ in header) + " |",
        ]
        for row in rows:
            # Pad row to match header length
            padded = row + [""] * (len(header) - len(row))
            lines.append("| " + " | ".join(clean(c) for c in padded) + " |")

        return "\n".join(lines)
