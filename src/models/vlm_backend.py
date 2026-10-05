"""
Vision-Language Model (VLM) OCR Backend.
Communicates with OpenAI-compatible Vision APIs (e.g. vLLM with Qwen3-VL, Ollama, etc.).
"""

import base64
import logging
import re
from typing import Dict, Any, List, Optional
import pymupdf as fitz
import requests

from .base import BaseOCRBackend
from ..schemas.ocr_output import OCRPage
from ..preprocessing.normalization import clean_whitespace, normalize_numbered_headings
from ..postprocessing.text_cleanup import (
    context_to_vlm_prompt,
    clean_context_bleed,
    extract_headings
)

logger = logging.getLogger(__name__)

GENERIC_VLM_RULES = """\
Extract all visibly printed text, tables, and mathematical formulas from this document image into structured Markdown.
STRICT GUIDELINES:
1. NO HALLUCINATION: Extract ONLY what is physically legible in the image. Do not invent, summarize, or describe the image.
2. TABLES: Convert all tabular data into clean GitHub-flavored Markdown tables (| Col 1 | Col 2 |).
3. FORMULAS: Format formulas using LaTeX notation ($...$ or $$...$$).
4. HEADINGS:
   - Level 1 Title / Major Header -> # [Title]
   - Level 2 Chapter / Section    -> ## [Section]
   - Level 3 Subtopic / Clause    -> ### [Subtopic]
5. PRESERVE exact wording, numbers, abbreviations, and punctuation.
6. If the page ends mid-sentence, output exactly where it ends. Do not append closing commentary.
"""


class VLMOCRBackend(BaseOCRBackend):
    """Vision-Language Model OCR Backend via REST API."""

    def __init__(
        self,
        base_url: str = "http://172.16.12.230:8003/v1",
        model: str = "Qwen/Qwen3-VL-8B-Instruct-FP8",
        dpi_scale: float = 1.7,
        timeout: int = 120,
        max_tokens: int = 4096,
        temperature: float = 0.0
    ):
        self.base_url = base_url
        self.model = model
        self.dpi_scale = dpi_scale
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.temperature = temperature

    @property
    def backend_name(self) -> str:
        return "vlm_vision_api"

    def rasterize_page(self, page: fitz.Page) -> str:
        """Render a PDF page to base64-encoded PNG image."""
        pix = page.get_pixmap(matrix=fitz.Matrix(self.dpi_scale, self.dpi_scale))
        return base64.b64encode(pix.tobytes("png")).decode("utf-8")

    def extract_page(
        self,
        page: fitz.Page,
        page_idx: int,
        heading_context: str = "",
        **kwargs
    ) -> OCRPage:
        """OCR a single page using the Vision-Language Model."""
        try:
            b64_img = self.rasterize_page(page)

            system_content = (
                "You are an expert Document OCR and Layout Analysis engine.\n"
                "Your objective is to transcribe image pages into structured Markdown with 100% precision."
            )
            if heading_context:
                system_content += f"\n\n{context_to_vlm_prompt(heading_context)}"

            payload = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system_content},
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_img}"}},
                            {"type": "text", "text": GENERIC_VLM_RULES},
                        ],
                    },
                ],
                "max_tokens": self.max_tokens,
                "temperature": self.temperature,
            }

            url = f"{self.base_url.rstrip('/')}/chat/completions"
            resp = requests.post(url, json=payload, timeout=self.timeout)
            if resp.status_code == 404 and "/v1" in self.base_url:
                fallback_url = self.base_url.replace("/v1", "").rstrip('/') + "/chat/completions"
                resp = requests.post(fallback_url, json=payload, timeout=self.timeout)

            resp.raise_for_status()
            raw_text = resp.json()["choices"][0]["message"]["content"]

            # Remove outer Markdown wrapper if any
            raw_text = re.sub(r"^```(?:markdown)?\s*\n", "", raw_text)
            raw_text = re.sub(r"\n```\s*$", "", raw_text)

            cleaned_bleed = clean_context_bleed(raw_text, heading_context)
            normalized = normalize_numbered_headings(clean_whitespace(cleaned_bleed))

            headings_found = []
            for h in extract_headings(normalized).split(" | "):
                if h.strip():
                    headings_found.append(h.strip())

            return OCRPage(
                page_number=page_idx + 1,
                text=normalized,
                is_scanned=True,
                tables=[],
                headings=headings_found,
                confidence=0.95,
                metadata={"backend": self.backend_name, "model": self.model}
            )

        except Exception as e:
            logger.warning(f"VLM OCR call failed for page {page_idx + 1}: {e}. Falling back to digital text.")
            # Fallback to digital text if available
            raw = page.get_text("text")
            return OCRPage(
                page_number=page_idx + 1,
                text=normalize_numbered_headings(clean_whitespace(raw)),
                is_scanned=False,
                tables=[],
                headings=[],
                confidence=0.5,
                metadata={"backend": "fallback_digital", "error": str(e)}
            )
