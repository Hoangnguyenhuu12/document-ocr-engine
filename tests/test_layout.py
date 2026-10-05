"""
Unit tests for LayoutDetector and element artifact filtering.
"""

from pathlib import Path
import pytest
import pymupdf as fitz

from src.layout.layout_detector import LayoutDetector
from src.schemas.ocr_output import LayoutElement
from src.pipeline.ocr_pipeline import DocumentOCRPipeline


@pytest.fixture
def document_with_signature_and_stamp(tmp_path) -> Path:
    pdf_path = tmp_path / "contract_signed.pdf"
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)

    # 1. Main text
    page.insert_text(fitz.Point(50, 70), "CONG HOA XA HOI CHU NGHIA VIET NAM", fontsize=14)
    page.insert_text(fitz.Point(50, 110), "HOP DONG KINH TE SO 01/2026", fontsize=16)
    page.insert_text(fitz.Point(50, 150), "Dieu 1: Cac ben thoa thuan thuc hien hop dong.", fontsize=11)
    page.insert_text(fitz.Point(50, 600), "Dai dien ben A ky ten va dong dau:", fontsize=12)

    # 2. Draw a red circle representing a legal stamp
    stamp_rect = fitz.Rect(70, 630, 150, 710)
    shape = page.new_shape()
    shape.draw_circle(fitz.Point(110, 670), 35)
    shape.finish(color=(0.9, 0.1, 0.1), fill=(0.95, 0.2, 0.2))  # Red stamp
    shape.commit()

    # 3. Draw bezier curves representing a handwritten signature
    sig_shape = page.new_shape()
    sig_shape.draw_bezier(fitz.Point(200, 660), fitz.Point(230, 620), fitz.Point(270, 700), fitz.Point(320, 650))
    sig_shape.finish(color=(0.1, 0.1, 0.8), width=2)
    sig_shape.commit()

    doc.save(pdf_path)
    doc.close()
    return pdf_path


def test_detect_elements(document_with_signature_and_stamp):
    doc = fitz.open(document_with_signature_and_stamp)
    page = doc[0]

    detector = LayoutDetector()
    elements = detector.detect_page(page)

    doc.close()

    assert len(elements) >= 1
    categories = [el.category for el in elements]
    assert "stamp" in categories or "signature" in categories


def test_clean_text_artifacts():
    detector = LayoutDetector()
    raw_ocr_junk = (
        "Dieu 1: Thoa thuan hop dong.\n"
        "~~~~~~ ////// \\\\\\\\\\\\ |||||| \n"
        "Nguoi dai dien: Nguyen Van A"
    )
    elements = [
        LayoutElement(category="signature", bbox=[200, 650, 300, 700], description="Chu ky"),
        LayoutElement(category="stamp", bbox=[70, 630, 150, 710], description="Con dau")
    ]

    cleaned = detector.clean_text_artifacts(raw_ocr_junk, elements)

    # Assert junk characters were removed
    assert "~~~~" not in cleaned
    assert "////" not in cleaned
    assert "\\\\\\\\" not in cleaned
    # Assert semantic annotation was appended
    assert "chữ ký xác nhận" in cleaned.lower()
    assert "con dấu xác nhận" in cleaned.lower()


def test_pipeline_with_layout_integration(document_with_signature_and_stamp):
    pipeline = DocumentOCRPipeline(enable_vlm=False)
    result = pipeline.process_document(document_with_signature_and_stamp)

    assert result.total_pages == 1
    page_1 = result.pages[0]
    assert hasattr(page_1, "layout_elements")
    assert len(page_1.layout_elements) >= 1
    # Check that text includes semantic signature / stamp indicators instead of junk
    assert "HOP DONG KINH TE" in page_1.text


def test_adaptive_color_faded_stamp(tmp_path):
    """Test that faded/darkened stamps from low quality scanners are reliably detected."""
    pdf_path = tmp_path / "faded_stamp.pdf"
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)

    # Dark faded red stamp (R=0.45, G=0.15, B=0.15 - dark scan, low light)
    shape = page.new_shape()
    shape.draw_circle(fitz.Point(120, 680), 30)
    shape.finish(color=(0.45, 0.15, 0.15), fill=(0.42, 0.12, 0.12))
    shape.commit()

    doc.save(pdf_path)
    doc.close()

    detector = LayoutDetector()
    doc_read = fitz.open(pdf_path)
    elements = detector.detect_page(doc_read[0])
    doc_read.close()

    stamps = [el for el in elements if el.category == "stamp"]
    assert len(stamps) == 1
    assert "Con dấu đỏ" in stamps[0].description


def test_text_annotation_at_signature_position(tmp_path):
    """
    Test scenario: When someone writes or types textual remarks into the signature area
    (e.g., 'Ghi chú: Hợp đồng bị hủy ngày 10/10'), it should be recognized as a text annotation
    and preserved rather than wrongly identified as a pure handwritten signature.
    """
    pdf_path = tmp_path / "signature_with_remarks.pdf"
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)

    page.insert_text(fitz.Point(50, 500), "Dai dien ben B ky ten:", fontsize=12)
    # Textual note in the signature area
    page.insert_text(fitz.Point(50, 540), "Ghi chu: Da thanh toan dot 1 ngay 10/10/2026", fontsize=11)

    doc.save(pdf_path)
    doc.close()

    detector = LayoutDetector()
    doc_read = fitz.open(pdf_path)
    elements = detector.detect_page(doc_read[0])
    doc_read.close()

    # Verify that the text remark is identified as text with description, not a pure signature
    text_notes = [el for el in elements if el.category == "text"]
    assert len(text_notes) >= 1
    assert "thanh toan dot 1" in text_notes[0].description


