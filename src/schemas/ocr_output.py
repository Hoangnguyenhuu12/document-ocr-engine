"""
Standardized OCR Output Schema for Document OCR Engine.
Independent of RAG or any consumer downstream applications.
"""

from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field


class OCRTable(BaseModel):
    """Structured representation of a table extracted from a page."""
    headers: List[str] = Field(default_factory=list, description="Column headers")
    rows: List[List[str]] = Field(default_factory=list, description="Table body rows")
    markdown: str = Field(default="", description="Clean GitHub-flavored Markdown table")
    bbox: Optional[List[float]] = Field(default=None, description="Bounding box [x0, y0, x1, y1]")


class OCRBlock(BaseModel):
    """Text block with coordinates and optional layout classification."""
    text: str
    block_type: str = Field(default="text", description="text, heading, table, formula, caption")
    bbox: Optional[List[float]] = None
    confidence: float = 1.0


class LayoutElement(BaseModel):
    """Detected structural element on document page (signature, stamp, figure, table, text)."""
    category: str = Field(description="signature, stamp, figure, table, text, heading")
    bbox: List[float] = Field(default_factory=list, description="Bounding box [x0, y0, x1, y1]")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    description: Optional[str] = Field(default=None, description="Human-readable description or tag")


class OCRPage(BaseModel):
    """Per-page extraction result with text, tables, and hierarchy."""
    page_number: int = Field(description="1-based page index")
    text: str = Field(description="Normalized page text in structured Markdown")
    is_scanned: bool = Field(default=False, description="True if extracted via VLM OCR, False if digital")
    tables: List[OCRTable] = Field(default_factory=list)
    layout_elements: List[LayoutElement] = Field(default_factory=list, description="Detected signatures, stamps, figures, tables")
    headings: List[str] = Field(default_factory=list, description="Hierarchy headings found on this page")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class OCROutput(BaseModel):
    """Top-level standardized document OCR output."""
    document_name: str
    total_pages: int
    full_text: str = Field(description="Unified concatenated Markdown across all pages")
    pages: List[OCRPage] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Extracted cover/metadata attributes")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
