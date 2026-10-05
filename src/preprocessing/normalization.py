"""
Text and Image Preprocessing Utilities for Document OCR Engine.
Focuses on text normalization, whitespace cleaning, and character sanitization.
"""

import re
from typing import List


def clean_whitespace(text: str) -> str:
    """Normalize line endings and multiple spaces while preserving paragraphs."""
    if not text:
        return ""
    text = re.sub(r"\r\n|\r", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def remove_image_markup(text: str) -> str:
    """Strip residual inline image links or Markdown image tags."""
    if not text:
        return ""
    return re.sub(r'!\[.*?\]\(https?://\S+\)', '', text)


def normalize_numbered_headings(text: str) -> str:
    """
    Standardize numbered section headings like:
    '1. Tổng quan' -> '### 1. Tổng quan'
    'I. Khái niệm' -> '## I. Khái niệm'
    """
    if not text:
        return ""

    lines = text.split("\n")
    normalized: List[str] = []

    # Match Roman numerals: I., II., III.
    roman_pattern = re.compile(r'^\s*(?:#+\s*)?(?:\*\*)?([IVXLCDM]+)\s*\.\s*(?:\*\*)?\s*([^\.\n]+?)(?:\s*\*\*)?\s*$')
    # Match Arabic numbers: 1., 2., 1.1, 1.2
    arabic_pattern = re.compile(r'^\s*(?:#+\s*)?(?:\*\*)?(\d+(?:\.\d+)*)\s*\.\s*(?:\*\*)?\s*([^\.\n]+?)(?:\s*\*\*)?\s*$')

    for line in lines:
        stripped = line.strip()
        if not stripped:
            normalized.append("")
            continue

        # Skip existing markdown headings
        if stripped.startswith("#"):
            normalized.append(line)
            continue

        # Roman numeral check
        m_roman = roman_pattern.match(stripped)
        if m_roman and len(m_roman.group(2).strip()) < 80:
            normalized.append(f"## {m_roman.group(1)}. {m_roman.group(2).strip()}")
            continue

        # Arabic numeral check
        m_arabic = arabic_pattern.match(stripped)
        if m_arabic and len(m_arabic.group(2).strip()) < 90 and not re.search(r'[\^=]', stripped):
            depth = len(m_arabic.group(1).split('.'))
            h_prefix = "#" * min(depth + 2, 5)
            normalized.append(f"{h_prefix} {m_arabic.group(1)}. {m_arabic.group(2).strip()}")
            continue

        normalized.append(line)

    return "\n".join(normalized)
