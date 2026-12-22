"""
OCR Backend Factory.
Instantiates and configures requested extraction backends.
"""

from typing import Dict, Any, Optional
from .base import BaseOCRBackend
from .digital_backend import PyMuPDFDigitalBackend
from .vlm_backend import VLMOCRBackend
from .tesseract_backend import TesseractOCRBackend


class OCRBackendFactory:
    """Factory to create backend instances from configuration."""

    @staticmethod
    def create_backend(backend_type: str, **kwargs) -> BaseOCRBackend:
        backend_type = backend_type.lower()
        if backend_type in ("digital", "pymupdf"):
            return PyMuPDFDigitalBackend(
                extract_tables=kwargs.get("extract_tables", True)
            )
        elif backend_type in ("vlm", "vision", "vision_api"):
            return VLMOCRBackend(
                base_url=kwargs.get("base_url", "http://172.16.12.230:8003/v1"),
                model=kwargs.get("model", "Qwen/Qwen3-VL-8B-Instruct-FP8"),
                dpi_scale=kwargs.get("dpi_scale", 1.7),
                timeout=kwargs.get("timeout", 120),
            )
        elif backend_type == "tesseract":
            return TesseractOCRBackend(
                tessdata_dir=kwargs["tessdata_dir"],
                language=kwargs.get("language", "vie"),
                dpi=kwargs.get("dpi", 300)
            )
        else:
            raise ValueError(f"Unknown OCR backend type: '{backend_type}'")
