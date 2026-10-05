# Document OCR Engine


Hệ thống nhận diện ký tự quang học (OCR) và bóc tách bố cục tài liệu độc lập, thiết kế theo kiến trúc module hóa linh hoạt, sẵn sàng tích hợp vào bất kỳ hệ thống tìm kiếm, phân tích dữ liệu, hoặc RAG pipeline nào.

---

## 1. Tính Năng Cốt Lõi

- **Kiến trúc Nhà Cung Cấp Độc Lập (Backend Abstraction)**:
  - `PyMuPDFDigitalBackend`: Đọc văn bản số tức thì, tự động phát hiện và chuyển đổi bảng biểu sang GitHub Flavored Markdown.
  - `VLMOCRBackend`: Nhận diện trang scan/ảnh qua mô hình Thị giác - Ngôn ngữ lớn (Vision-Language Model như Qwen3-VL qua OpenAI-compatible API).
- **Phân Loại Trang Thông Minh**: Tự động nhận diện trang kỹ thuật số và trang scan để định tuyến tối ưu tài nguyên.
- **Bóc Tách Bố Cục Chuyên Sâu (Layout Detection)**: Tự động phát hiện con dấu (đỏ/xanh), chữ ký tay, đồ họa/hình ảnh và bảng biểu; loại bỏ nhiễu OCR sinh ra từ chữ ký.
- **Theo Dõi Ngữ Cảnh Tiêu Đề Xuyên Trang (Context Tracking)**: Duy trì thứ bậc đề mục giữa các trang kế tiếp, áp dụng quy tắc chống ảo giác (Anti-Hallucination) cho mô hình thị giác.
- **Làm Sạch Hiện Tượng Rò Rỉ Ngữ Cảnh (Clean Context Bleed)**: Loại bỏ các dòng breadcrumb rò rỉ và tiêu đề lặp lại ở chân trang.
- **Chuẩn Hóa Dữ Liệu Đầu Ra (Standardized Schema)**: Trả về cấu trúc JSON `OCROutput` gồm các `OCRPage`, `OCRTable`, `OCRBlock`, `LayoutElement` độc lập, sẵn sàng cho downstream applications.

---

## 2. Cài Đặt

```bash
cd document-ocr-engine
pip install -r requirements.txt
```

---

## 3. Sử Dụng Qua Dòng Lệnh (CLI)

```bash
# Xuất kết quả dạng JSON chuẩn
python cli.py sample.pdf --output result.json

# Xuất kết quả dạng Markdown trọn vẹn
python cli.py sample.pdf --format markdown --output result.md

# Chỉ chạy trích xuất số (không gọi VLM)
python cli.py sample.pdf --no-vlm --output result.json
```

---

## 4. Chạy REST API Server

Khởi động server FastAPI:

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

- **Health check**: `GET http://localhost:8000/health`
- **OCR Process (File Upload)**: `POST http://localhost:8000/ocr/process` (Multipart Form: `file`, `backend`, `clean_bleed`)
- **OCR Process (Local Path)**: `POST http://localhost:8000/ocr/process-path` (JSON body: `{"file_path": "path/to/doc.pdf"}`)

---

## 5. Sử Dụng Trong Python Code

```python
from src.pipeline.ocr_pipeline import DocumentOCRPipeline

# Khởi tạo từ file cấu hình YAML hoặc tham số trực tiếp
pipeline = DocumentOCRPipeline.from_config_file("configs/default.yaml")
output = pipeline.process_document("path/to/document.pdf")

print(f"Tổng số trang: {output.total_pages}")
for page in output.pages:
    print(f"Trang {page.page_number} (Scan: {page.is_scanned}): {len(page.text)} ký tự")
    print(f"Các phần tử bố cục: {[e.category for e in page.layout_elements]}")
```

---

## 6. Cấu Trúc Thư Mục

```text
document-ocr-engine/
├── api/
│   └── main.py               # REST API endpoints (FastAPI)
├── configs/
│   └── default.yaml          # Cấu hình ngưỡng ký tự, VLM endpoint, window size
├── src/
│   ├── layout/               # Nhận diện bố cục (chữ ký, con dấu, bảng, hình ảnh)
│   ├── models/               # Tầng trừu tượng Backends (Digital, VLM, Factory)
│   ├── pipeline/             # Bộ điều phối Pipeline lai (DocumentOCRPipeline)
│   ├── postprocessing/       # Làm sạch văn bản, heading context tracking
│   ├── preprocessing/        # Chuẩn hóa khoảng trắng, đánh số đề mục
│   └── schemas/              # JSON Schema chuẩn (OCROutput, OCRPage, LayoutElement, ...)
├── tests/                    # Bộ unit tests độc lập (pytest)
├── cli.py                    # Giao diện dòng lệnh (CLI)
├── pyproject.toml            # Cấu hình đóng gói dự án
├── requirements.txt          # Danh sách thư viện phụ thuộc
├── .gitignore                # Danh sách loại trừ tệp rác khi commit
└── README.md
```

