"""
Command-Line Interface (CLI) for Standalone Document OCR Engine.
Usage:
    python cli.py sample.pdf --output result.json
    python cli.py sample.pdf --format markdown --output result.md
"""

import argparse
import json
import sys
from pathlib import Path

# Configure utf-8 encoding for stdout on Windows
if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

# Add current dir to path if executed directly
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.pipeline.ocr_pipeline import DocumentOCRPipeline


def main():
    parser = argparse.ArgumentParser(description="Standalone Document OCR & Layout Extraction CLI")
    parser.add_argument("input_pdf", type=str, help="Path to input PDF file")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Path to YAML config")
    parser.add_argument("--output", "-o", type=str, default="", help="Path to output file")
    parser.add_argument("--format", "-f", choices=["json", "markdown"], default="json", help="Output format")
    parser.add_argument("--no-vlm", action="store_true", help="Disable VLM vision calls, use digital only")

    args = parser.parse_args()

    input_path = Path(args.input_pdf)
    if not input_path.exists():
        print(f"Error: File not found: {input_path}", file=sys.stderr)
        sys.exit(1)

    config_path = Path(__file__).parent / args.config
    if config_path.exists():
        pipeline = DocumentOCRPipeline.from_config_file(config_path)
    else:
        pipeline = DocumentOCRPipeline()

    if args.no_vlm:
        pipeline.enable_vlm = False

    def progress(current, total, msg):
        print(f"[{current}/{total}] {msg}")

    print(f"Processing '{input_path.name}'...")
    result = pipeline.process_document(input_path, progress_callback=progress)

    if args.format == "markdown":
        out_content = result.full_text
    else:
        out_content = json.dumps(result.model_dump(), ensure_ascii=False, indent=2)

    if args.output:
        out_path = Path(args.output)
        out_path.write_text(out_content, encoding="utf-8")
        print(f"Successfully saved {args.format.upper()} result to: {out_path}")
    else:
        print("\n--- OCR OUTPUT PREVIEW ---")
        print(out_content[:1500])
        if len(out_content) > 1500:
            print(f"\n... [Total length: {len(out_content)} chars]")


if __name__ == "__main__":
    main()
