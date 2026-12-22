from .base import BaseOCRBackend
from .digital_backend import PyMuPDFDigitalBackend
from .vlm_backend import VLMOCRBackend
from .tesseract_backend import TesseractOCRBackend
from .factory import OCRBackendFactory

__all__ = [
    "BaseOCRBackend",
    "PyMuPDFDigitalBackend",
    "VLMOCRBackend",
    "TesseractOCRBackend",
    "OCRBackendFactory",
]
