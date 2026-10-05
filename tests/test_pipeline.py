"""
Integration tests for DocumentOCRPipeline with digital PDFs.
"""

from pathlib import Path
import pymupdf as fitz
import pytest

from src.pipeline.ocr_pipeline import DocumentOCRPipeline


@pytest.fixture
def sample_pdf(tmp_path) -> Path:
    """Generate a clean 2-page digital PDF with headings and content."""
    pdf_path = tmp_path / "test_doc.pdf"
    doc = fitz.open()

    # Page 1
    page1 = doc.new_page()
    page1.insert_text(
        fitz.Point(50, 72),
        "# Financial Report 2026\n\nRevenue and net income overview...",
        fontsize=12
    )

    # Page 2
    page2 = doc.new_page()
    page2.insert_text(
        fitz.Point(50, 72),
        "## Operating Expenses Breakdown\n\nQuarterly budget distribution...",
        fontsize=12
    )

    doc.save(pdf_path)
    doc.close()
    return pdf_path


def test_pipeline_digital_execution(sample_pdf):
    pipeline = DocumentOCRPipeline(min_char_threshold=10, enable_vlm=False)
    result = pipeline.process_document(sample_pdf)

    assert result.document_name == "test_doc.pdf"
    assert result.total_pages == 2
    assert len(result.pages) == 2

    # Check page 1
    assert result.pages[0].page_number == 1
    assert result.pages[0].is_scanned is False
    assert "Financial Report" in result.pages[0].text

    # Check page 2
    assert result.pages[1].page_number == 2
    assert "Operating Expenses Breakdown" in result.pages[1].text

    # Check unified text
    assert "# Trang 1" in result.full_text
    assert "# Trang 2" in result.full_text
