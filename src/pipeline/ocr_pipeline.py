"""
Central Document OCR Pipeline Orchestrator.
Coordinates hybrid digital/scanned classification, VLM windowing, context propagation,
and produces standardized OCROutput schemas.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Callable, Union

import pymupdf as fitz
import yaml

from ..schemas.ocr_output import OCROutput, OCRPage
from ..models.digital_backend import PyMuPDFDigitalBackend
from ..models.vlm_backend import VLMOCRBackend
from ..models.tesseract_backend import TesseractOCRBackend
from ..postprocessing.text_cleanup import extract_headings, merge_heading_contexts
from ..layout.layout_detector import LayoutDetector, LayoutConfig

logger = logging.getLogger(__name__)


class DocumentOCRPipeline:
    """Independent end-to-end document OCR and layout analysis pipeline."""

    def __init__(
        self,
        min_char_threshold: int = 15,
        window_size: int = 3,
        enable_vlm: bool = True,
        vlm_base_url: str = "http://172.16.12.230:8003/v1",
        vlm_model: str = "Qwen/Qwen3-VL-8B-Instruct-FP8",
        dpi_scale: float = 1.7,
        timeout: int = 120,
        layout_config: Optional[Union[LayoutConfig, Dict[str, Any]]] = None,
        tessdata_dir: Optional[Union[str, Path]] = None,
        tesseract_language: str = "vie",
    ):
        self.min_char_threshold = min_char_threshold
        self.window_size = window_size
        self.enable_vlm = enable_vlm

        self.digital_backend = PyMuPDFDigitalBackend(extract_tables=True)
        self.vlm_backend = VLMOCRBackend(
            base_url=vlm_base_url,
            model=vlm_model,
            dpi_scale=dpi_scale,
            timeout=timeout
        ) if enable_vlm else None
        # Local OCR for scanned pages, used when the VLM is off
        self.tesseract_backend = (
            TesseractOCRBackend(tessdata_dir, language=tesseract_language) if tessdata_dir else None
        )

        if isinstance(layout_config, dict):
            layout_obj = LayoutConfig.from_dict(layout_config)
        else:
            layout_obj = layout_config or LayoutConfig()
        self.layout_detector = LayoutDetector(config=layout_obj)

    @classmethod
    def from_config_file(cls, config_path: Union[str, Path]) -> "DocumentOCRPipeline":
        """Instantiate pipeline from a YAML configuration file."""
        path = Path(config_path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")

        with open(path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        engine_cfg = cfg.get("engine", {})
        vlm_cfg = cfg.get("backends", {}).get("vlm", {})
        layout_cfg = cfg.get("layout", {})

        return cls(
            min_char_threshold=engine_cfg.get("min_char_threshold", 15),
            window_size=engine_cfg.get("window_size", 3),
            enable_vlm=vlm_cfg.get("enabled", True),
            vlm_base_url=vlm_cfg.get("base_url", "http://172.16.12.230:8003/v1"),
            vlm_model=vlm_cfg.get("model", "Qwen/Qwen3-VL-8B-Instruct-FP8"),
            dpi_scale=engine_cfg.get("dpi_scale", 1.7),
            timeout=engine_cfg.get("timeout", 120),
            layout_config=layout_cfg,
        )


    def process_document(
        self,
        file_path: Union[str, Path],
        progress_callback: Optional[Callable[[int, int, str], None]] = None
    ) -> OCROutput:
        """
        Process an entire PDF document through the hybrid pipeline.
        Returns standardized OCROutput.
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        doc = fitz.open(path)
        n_pages = len(doc)
        if n_pages == 0:
            doc.close()
            return OCROutput(
                document_name=path.name,
                total_pages=0,
                full_text="",
                pages=[],
                confidence=1.0
            )

        # 1. Classify pages into digital vs scanned
        page_types: List[Tuple[int, bool]] = []
        for idx in range(n_pages):
            raw = doc[idx].get_text("text").strip()
            is_digital = len(raw) >= self.min_char_threshold
            page_types.append((idx, is_digital))

        pages_dict: Dict[int, OCRPage] = {}
        heading_context = ""
        i = 0

        while i < n_pages:
            idx, is_digital = page_types[i]

            if is_digital or not self.enable_vlm:
                # Digital extraction, or local OCR of a scanned page
                backend = self.digital_backend
                if not is_digital and self.tesseract_backend is not None:
                    backend = self.tesseract_backend
                    if progress_callback:
                        progress_callback(i, n_pages, f"Đang nhận dạng chữ, trang {i + 1}/{n_pages}…")
                page_obj = backend.extract_page(
                    doc[idx],
                    idx,
                    heading_context=heading_context
                )
                pages_dict[idx] = page_obj

                # Update context
                cur_h = extract_headings(page_obj.text)
                if cur_h:
                    heading_context = merge_heading_contexts(heading_context, cur_h)

                if progress_callback:
                    progress_callback(i + 1, n_pages, f"Đã đọc trang {i + 1}/{n_pages}")
                i += 1

            else:
                # Scanned pages window
                window_indices: List[int] = []
                while i < n_pages and not page_types[i][1] and len(window_indices) < self.window_size:
                    window_indices.append(i)
                    i += 1

                start_p, end_p = window_indices[0] + 1, window_indices[-1] + 1
                if progress_callback:
                    progress_callback(
                        window_indices[0] + 1,
                        n_pages,
                        f"Đang chạy OCR VLM trang {start_p}-{end_p}/{n_pages}..."
                    )

                if len(window_indices) == 1:
                    p_idx = window_indices[0]
                    page_obj = self.vlm_backend.extract_page(
                        doc[p_idx],
                        p_idx,
                        heading_context=heading_context
                    )
                    pages_dict[p_idx] = page_obj
                    cur_h = extract_headings(page_obj.text)
                    if cur_h:
                        heading_context = merge_heading_contexts(heading_context, cur_h)
                else:
                    window_pages: Dict[int, OCRPage] = {}
                    with ThreadPoolExecutor(max_workers=len(window_indices)) as executor:
                        futures = {
                            executor.submit(
                                self.vlm_backend.extract_page,
                                doc[p_idx],
                                p_idx,
                                heading_context
                            ): p_idx
                            for p_idx in window_indices
                        }
                        for future in as_completed(futures):
                            p_idx = futures[future]
                            window_pages[p_idx] = future.result()

                    for p_idx in window_indices:
                        p_res = window_pages[p_idx]
                        pages_dict[p_idx] = p_res
                        cur_h = extract_headings(p_res.text)
                        if cur_h:
                            heading_context = merge_heading_contexts(heading_context, cur_h)

        # Post-process layout analysis and filter non-text artifacts (signatures, stamps)
        for idx in range(n_pages):
            if idx in pages_dict:
                p_obj = pages_dict[idx]
                elems = self.layout_detector.detect_page(
                    doc[idx], tables=None if p_obj.is_scanned else p_obj.tables
                )
                p_obj.layout_elements = elems
                p_obj.text = self.layout_detector.clean_text_artifacts(p_obj.text, elems)

        doc.close()

        # Assemble full document result
        ordered_pages: List[OCRPage] = [pages_dict[idx] for idx in range(n_pages) if idx in pages_dict]
        full_text = "\n\n---\n\n".join(
            f"# Trang {p.page_number}\n\n{p.text}" for p in ordered_pages
        )

        return OCROutput(
            document_name=path.name,
            total_pages=n_pages,
            full_text=full_text,
            pages=ordered_pages,
            confidence=1.0
        )

    def process(
        self,
        file_path: Union[str, Path],
        backend_override: Optional[str] = None,
        clean_bleed: bool = True,
        progress_callback: Optional[Callable[[int, int, str], None]] = None
    ) -> OCROutput:
        """Alias wrapper for process_document to ensure backward compatibility with API callers."""
        original_vlm_state = self.enable_vlm
        try:
            if backend_override == "digital":
                self.enable_vlm = False
            elif backend_override in ("vlm", "vision"):
                self.enable_vlm = True
            return self.process_document(file_path=file_path, progress_callback=progress_callback)
        finally:
            self.enable_vlm = original_vlm_state


# Alias for backward compatibility
OCRPipeline = DocumentOCRPipeline

