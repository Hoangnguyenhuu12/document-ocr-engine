"""
Unit tests for postprocessing and context tracking.
"""

from src.postprocessing.text_cleanup import (
    extract_headings,
    merge_heading_contexts,
    context_to_vlm_prompt,
    clean_context_bleed,
)


def test_generic_heading_extraction():
    text = (
        "# Phần 1: Tổng Quan Dự Án\n"
        "Đoạn mở đầu giới thiệu...\n\n"
        "## Mục 1.1: Phạm vi công việc\n"
        "Chi tiết phạm vi...\n\n"
        "### Điểm a: Yêu cầu kỹ thuật\n"
        "Nội dung chi tiết..."
    )
    headings = extract_headings(text)
    assert "# Phần 1" in headings
    assert "## Mục 1.1" in headings
    assert "### Điểm a" in headings


def test_generic_vlm_prompt_generation():
    ctx = "# Hợp đồng kinh tế | ## Điều 1: Đối tượng"
    prompt = context_to_vlm_prompt(ctx)
    assert "Major Section / Part: Hợp đồng kinh tế" in prompt
    assert "Chapter / Module: Điều 1: Đối tượng" in prompt
    assert "CRITICAL ANTI-HALLUCINATION RULES" in prompt


def test_merge_heading_contexts():
    ctx1 = "# Chương 1 | ## Mục 1"
    ctx2 = "## Mục 2 | ### Tiểu mục A"
    merged = merge_heading_contexts(ctx1, ctx2)
    assert "# Chương 1" in merged
    assert "## Mục 2" in merged
    assert "### Tiểu mục A" in merged


def test_clean_context_bleed():
    # 1. Breadcrumb leak
    dirty_text = (
        "# Trang 1 | ## Phần 2\n"
        "Văn bản chính thức của tài liệu.\n"
        "Nội dung tiếp diễn."
    )
    cleaned = clean_context_bleed(dirty_text)
    assert "# Trang 1 | ## Phần 2" not in cleaned
    assert "Văn bản chính thức của tài liệu." in cleaned

    # 2. Trailing echo
    trailing_text = (
        "Đoạn kết thúc trang.\n"
        "## Điều 1: Đối tượng"
    )
    cleaned_trailing = clean_context_bleed(trailing_text, heading_context="## Điều 1: Đối tượng")
    assert "## Điều 1: Đối tượng" not in cleaned_trailing
    assert "Đoạn kết thúc trang." in cleaned_trailing
