"""Local OCR of scanned Vietnamese pages. fixtures/tessdata holds vie.traineddata of tessdata_fast (Apache-2.0)."""

from pathlib import Path

import pymupdf
import pytest

from src.models.tesseract_backend import TesseractOCRBackend
from src.pipeline.ocr_pipeline import DocumentOCRPipeline

TESSDATA = Path(__file__).parent / "fixtures" / "tessdata"
TEXT = "Nhân viên sử dụng Phụ lục theo Nghị định số 25 của Chính phủ"


@pytest.fixture
def mixed_pdf(tmp_path):
    """Page 1 has digital text, page 2 is only a picture of Vietnamese text."""
    src = pymupdf.open()
    # MuPDF's bundled font covers Vietnamese on every operating system
    src.new_page(width=595, height=200).insert_htmlbox((40, 40, 560, 160), f"<p style='font-size:16px'>{TEXT}</p>")
    out = pymupdf.open()
    out.new_page().insert_text((50, 70), "This page has a digital text layer.")
    page = out.new_page(width=595, height=200)
    page.insert_image(page.rect, pixmap=src[0].get_pixmap(dpi=200))
    out.save(tmp_path / "mixed.pdf")
    return tmp_path / "mixed.pdf"


def test_scanned_page_is_read_with_spaces_kept(mixed_pdf):
    out = DocumentOCRPipeline(enable_vlm=False, tessdata_dir=TESSDATA).process_document(mixed_pdf)
    assert [p.is_scanned for p in out.pages] == [False, True]
    assert "digital text layer" in out.pages[0].text
    for words in ("sử dụng", "Phụ lục", "Nghị định", "25"):
        assert words in out.pages[1].text


def test_without_language_data_scans_stay_empty(mixed_pdf):
    out = DocumentOCRPipeline(enable_vlm=False).process_document(mixed_pdf)
    assert out.pages[1].text == ""


def test_missing_language_file_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError):
        TesseractOCRBackend(tmp_path)
