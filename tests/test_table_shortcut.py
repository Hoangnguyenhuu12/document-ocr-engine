"""The slow table search runs only on pages that may hold a table."""

import pymupdf

from src.models.digital_backend import PyMuPDFDigitalBackend as Backend


def page_with(draw):
    page = pymupdf.open().new_page()
    draw(page)
    return page


def test_prose_is_skipped():
    def draw(page):
        page.draw_rect(page.rect, fill=(1, 1, 1))  # page background
        page.draw_line((72, 700), (80, 700))  # footnote mark
        for i in range(20):
            page.insert_text((72, 80 + 16 * i), "Mot dong van xuoi binh thuong khong co cot nao ca", fontsize=11)

    page = page_with(draw)
    assert not Backend.may_have_table(page)
    assert "van xuoi" in Backend().extract_page(page, 0).text


def test_ruled_and_borderless_tables_are_searched():
    def ruled(page):
        for y in (100, 120, 140):
            page.draw_line((72, y), (400, y))

    def borderless(page):
        for i in range(3):
            for x in (72, 200, 330):
                page.insert_text((x, 100 + 18 * i), f"o {i}", fontsize=11)

    assert Backend.may_have_table(page_with(ruled))
    assert Backend.may_have_table(page_with(borderless))
