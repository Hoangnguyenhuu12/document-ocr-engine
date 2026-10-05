"""
Digital PyMuPDF Extraction Backend with Markdown Table Parsing.
Extracts native text and tables from digital PDF documents at native speed.
"""

import re
import logging
from typing import List, Any, Optional
import pymupdf as fitz

from .base import BaseOCRBackend
from ..schemas.ocr_output import OCRPage, OCRTable
from ..preprocessing.normalization import clean_whitespace, normalize_numbered_headings
from ..postprocessing.text_cleanup import extract_headings, clean_context_bleed

logger = logging.getLogger(__name__)


class PyMuPDFDigitalBackend(BaseOCRBackend):
    """Native digital PDF text and table extractor."""

    def __init__(self, extract_tables: bool = True):
        self._extract_tables = extract_tables

    @property
    def backend_name(self) -> str:
        return "pymupdf_digital"

    @staticmethod
    def table_to_markdown_and_obj(table: Any) -> Optional[OCRTable]:
        """Convert a PyMuPDF Table object into a structured OCRTable and Markdown."""
        try:
            rows = table.extract()
            if not rows or len(rows) < 1:
                return None

            def clean_cell(cell: Any) -> str:
                if cell is None:
                    return ""
                c_str = str(cell).replace("\r", " ").replace("\n", " ")
                c_str = re.sub(r"\s+", " ", c_str)
                return c_str.replace("|", "\\|").strip()

            headers = [clean_cell(c) for c in rows[0]]
            if not any(headers):
                headers = [f"Col {idx+1}" for idx in range(len(headers))]

            col_count = len(headers)
            body_rows: List[List[str]] = []
            md_lines = [
                "| " + " | ".join(headers) + " |",
                "| " + " | ".join(["---"] * col_count) + " |"
            ]

            for row in rows[1:]:
                cells = [clean_cell(c) for c in row]
                while len(cells) < col_count:
                    cells.append("")
                body_rows.append(cells[:col_count])
                md_lines.append("| " + " | ".join(cells[:col_count]) + " |")

            md_str = "\n".join(md_lines)
            bbox = list(table.bbox) if hasattr(table, "bbox") else None

            return OCRTable(
                headers=headers,
                rows=body_rows,
                markdown=md_str,
                bbox=bbox
            )
        except Exception as e:
            logger.warning(f"Error converting table to markdown: {e}")
            return None

    def extract_page(
        self,
        page: fitz.Page,
        page_idx: int,
        heading_context: str = "",
        **kwargs
    ) -> OCRPage:
        """Extract text and tables from a digital PDF page."""
        tables_list = []
        if self._extract_tables:
            try:
                tabs = page.find_tables()
                tables_list = tabs.tables if hasattr(tabs, "tables") else []
            except Exception:
                tables_list = []

        ocr_tables: List[OCRTable] = []
        content_parts: List[str] = []

        if not tables_list:
            raw_text = page.get_text("text")
            content_parts.append(raw_text)
        else:
            table_bboxes = [tab.bbox for tab in tables_list]
            blocks = page.get_text("blocks")
            inserted_tables = set()

            for block in blocks:
                bx0, by0, bx1, by1, btext, bno, btype = block
                block_rect = fitz.Rect(bx0, by0, bx1, by1)

                is_inside = False
                for t_idx, t_bbox in enumerate(table_bboxes):
                    t_rect = fitz.Rect(t_bbox)
                    if t_rect.intersects(block_rect):
                        is_inside = True
                        if t_idx not in inserted_tables:
                            t_obj = self.table_to_markdown_and_obj(tables_list[t_idx])
                            if t_obj:
                                ocr_tables.append(t_obj)
                                content_parts.append("\n\n" + t_obj.markdown + "\n\n")
                            inserted_tables.add(t_idx)
                        break

                if not is_inside and btext.strip():
                    content_parts.append(btext.strip())

            for t_idx, tab in enumerate(tables_list):
                if t_idx not in inserted_tables:
                    t_obj = self.table_to_markdown_and_obj(tab)
                    if t_obj:
                        ocr_tables.append(t_obj)
                        content_parts.append("\n\n" + t_obj.markdown + "\n\n")

        full_raw = "\n\n".join(content_parts)
        cleaned = clean_whitespace(full_raw)
        normalized = normalize_numbered_headings(cleaned)
        cleaned_bleed = clean_context_bleed(normalized, heading_context)

        headings_found = []
        for h in extract_headings(cleaned_bleed).split(" | "):
            if h.strip():
                headings_found.append(h.strip())

        return OCRPage(
            page_number=page_idx + 1,
            text=cleaned_bleed,
            is_scanned=False,
            tables=ocr_tables,
            headings=headings_found,
            confidence=1.0,
            metadata={"backend": self.backend_name}
        )
