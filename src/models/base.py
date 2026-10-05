"""
Base Abstraction for OCR Backends in Document OCR Engine.
Enables swappable backends (Digital PyMuPDF, Vision-Language Models, PaddleOCR, etc.).
"""

from abc import ABC, abstractmethod
from typing import Tuple, Dict, Any, Optional
import pymupdf as fitz
from ..schemas.ocr_output import OCRPage


class BaseOCRBackend(ABC):
    """Abstract interface for document extraction backends."""

    @property
    @abstractmethod
    def backend_name(self) -> str:
        """Identifier name of the backend."""
        pass

    @abstractmethod
    def extract_page(
        self,
        page: fitz.Page,
        page_idx: int,
        heading_context: str = "",
        **kwargs
    ) -> OCRPage:
        """
        Extract text, tables, and structure from a single document page.
        Returns standardized OCRPage object.
        """
        pass
