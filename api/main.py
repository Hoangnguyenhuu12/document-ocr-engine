"""
FastAPI entrypoint for Document OCR Engine.
Provides HTTP REST endpoints for document OCR processing.
"""

from pathlib import Path
import shutil
import tempfile
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import sys
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.pipeline.ocr_pipeline import DocumentOCRPipeline, OCRPipeline

from src.schemas.ocr_output import OCROutput

app = FastAPI(
    title="Document OCR Engine API",
    version="1.0.0",
    description="Standalone OCR engine service supporting digital native extraction and VLM backends."
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

config_path = BASE_DIR / "configs" / "default.yaml"
if config_path.exists():
    pipeline = DocumentOCRPipeline.from_config_file(config_path)
else:
    pipeline = DocumentOCRPipeline()


class ProcessPathRequest(BaseModel):
    file_path: str
    backend: str = "auto"
    clean_bleed: bool = True


@app.get("/health")
def health():
    return {"status": "healthy", "service": "document-ocr-engine"}


@app.post("/ocr/process-path", response_model=OCROutput)
async def process_ocr_path(req: ProcessPathRequest):
    """
    Process local document via JSON request body.
    """
    target_path = Path(req.file_path)
    if not target_path.exists():
        raise HTTPException(status_code=404, detail=f"File not found: {req.file_path}")

    try:
        result = pipeline.process(
            target_path,
            backend_override=None if req.backend == "auto" else req.backend,
            clean_bleed=req.clean_bleed
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ocr/process", response_model=OCROutput)
async def process_ocr(
    file: UploadFile = File(None),
    file_path: str = Form(None),
    backend: str = Form("auto"),
    clean_bleed: bool = Form(True)
):
    """
    Process document and return standardized OCROutput.
    Accepts either an uploaded file (multipart/form-data) or a local file_path.
    """
    temp_path = None
    try:
        if file is not None:
            suffix = Path(file.filename or "doc.pdf").suffix
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                shutil.copyfileobj(file.file, tmp)
                temp_path = Path(tmp.name)
            target_path = temp_path
        elif file_path:
            target_path = Path(file_path)
            if not target_path.exists():
                raise HTTPException(status_code=404, detail=f"File not found: {file_path}")
        else:
            raise HTTPException(status_code=400, detail="Must provide either 'file' or 'file_path'")

        result = pipeline.process(
            target_path,
            backend_override=None if backend == "auto" else backend,
            clean_bleed=clean_bleed
        )
        return result
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if temp_path and temp_path.exists():
            temp_path.unlink(missing_ok=True)

