"""
Local Tesseract OCR Backend.
Uses the Tesseract engine built into PyMuPDF: it runs on the CPU, needs no server and sends
nothing off the machine. Only a folder with <language>.traineddata files is required.
"""

import logging
from pathlib import Path
from typing import Union

import pymupdf as fitz

from .base import BaseOCRBackend
from ..schemas.ocr_output import OCRPage
from ..preprocessing.normalization import clean_whitespace, normalize_numbered_headings
from ..postprocessing.text_cleanup import extract_headings

logger = logging.getLogger(__name__)


class TesseractOCRBackend(BaseOCRBackend):
    """OCR of scanned pages with Tesseract."""

    MAX_SIDE_PIXELS = 5000  # photos can have huge page sizes; more pixels only cost time

    def __init__(self, tessdata_dir: Union[str, Path], language: str = "vie", dpi: int = 300):
        self.tessdata_dir = Path(tessdata_dir)
        self.language = language
        self.dpi = dpi
        for lang in language.split("+"):
            if not (self.tessdata_dir / f"{lang}.traineddata").exists():
                raise FileNotFoundError(f"Tesseract language file not found: {self.tessdata_dir / lang}.traineddata")

    @property
    def backend_name(self) -> str:
        return "tesseract"

    def _read(self, page: fitz.Page) -> str:
        dpi = min(self.dpi, int(self.MAX_SIDE_PIXELS * 72 / max(page.rect.width, page.rect.height)))
        textpage = page.get_textpage_ocr(
            language=self.language, dpi=max(dpi, 1), full=True, tessdata=str(self.tessdata_dir)
        )
        blocks = []
        for block in page.get_text("dict", textpage=textpage)["blocks"]:
            # Each recognised word is a span of its own. Joining them here keeps the spaces that
            # PyMuPDF's plain text output loses ("sử dụng" -> "sửdụng").
            lines = [" ".join(" ".join(s["text"] for s in line["spans"]).split()) for line in block.get("lines", [])]
            text = "\n".join(line for line in lines if line)
            if text:
                blocks.append(text)
        return "\n\n".join(blocks)

    def extract_page(self, page: fitz.Page, page_idx: int, heading_context: str = "", **kwargs) -> OCRPage:
        """OCR a single scanned page."""
        metadata = {"backend": self.backend_name, "language": self.language}
        try:
            text = normalize_numbered_headings(clean_whitespace(self._read(page)))
        except Exception as e:
            logger.warning(f"Tesseract failed for page {page_idx + 1}: {e}")
            text, metadata["error"] = "", str(e)
        return OCRPage(
            page_number=page_idx + 1,
            text=text,
            is_scanned=True,
            headings=[h.strip() for h in extract_headings(text).split(" | ") if h.strip()],
            metadata=metadata
        )
