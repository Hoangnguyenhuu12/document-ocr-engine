"""
Unit tests for OCR Schema models.
"""

from src.schemas.ocr_output import OCROutput, OCRPage, OCRTable, OCRBlock


def test_ocr_table_creation():
    table = OCRTable(
        headers=["Tên Cột 1", "Tên Cột 2"],
        rows=[["Giá trị 1", "Giá trị 2"]],
        markdown="| Tên Cột 1 | Tên Cột 2 |\n| --- | --- |\n| Giá trị 1 | Giá trị 2 |",
        bbox=[10.0, 20.0, 100.0, 200.0]
    )
    assert len(table.headers) == 2
    assert table.rows[0][1] == "Giá trị 2"
    assert "| --- |" in table.markdown


def test_ocr_page_and_output():
    page = OCRPage(
        page_number=1,
        text="# Tiêu đề trang 1\nNội dung văn bản.",
        is_scanned=False,
        headings=["# Tiêu đề trang 1"],
        confidence=1.0
    )
    output = OCROutput(
        document_name="test.pdf",
        total_pages=1,
        full_text="# Tiêu đề trang 1\nNội dung văn bản.",
        pages=[page],
        confidence=1.0
    )
    assert output.total_pages == 1
    assert len(output.pages) == 1
    assert output.pages[0].page_number == 1
    dumped = output.model_dump()
    assert dumped["document_name"] == "test.pdf"
