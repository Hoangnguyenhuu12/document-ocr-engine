"""
Document Layout and Element Detector.
Detects structural and non-text elements on document pages:
- Signatures (Chữ ký tay)
- Stamps / Seals (Con dấu mộc đỏ, mộc xanh thích ứng màu)
- Figures / Images (Hình ảnh minh họa, biểu đồ, logo)
- Tables (Bảng biểu)
- Handwritten notes / text annotations at signature zones.
Filters out OCR noise generated when classical OCR tries to scan signatures and graphics.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
import re
import pymupdf as fitz

from ..schemas.ocr_output import LayoutElement, OCRTable


@dataclass
class LayoutConfig:
    """Configurable thresholds for layout, stamp and signature detection."""
    stamp_min_size: float = 30.0
    stamp_max_size: float = 180.0
    stamp_red_min_ratio: float = 1.45       # Ratio of R / max(G, B) to handle dark/light scan
    stamp_blue_min_ratio: float = 1.35      # Ratio of B / max(R, G)
    stamp_min_color_intensity: float = 0.30  # Min color value to distinguish from dark ink/gray
    sig_min_width: float = 30.0
    sig_max_width: float = 350.0
    sig_min_height: float = 15.0
    sig_max_height: float = 160.0
    sig_min_page_y_ratio: float = 0.50
    sig_anchor_y_ratio: float = 0.55
    signature_keywords: List[str] = field(default_factory=lambda: [
        "ký tên", "chữ ký", "người ký", "người lập", "thủ trưởng", "giám đốc",
        "kế toán trưởng", "xác nhận", "phê duyệt", "signature", "signed by", "authorized",
        "ky ten", "chu ky", "nguoi ky", "nguoi lap", "thu truong", "giam doc", "xac nhan"
    ])


    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "LayoutConfig":
        if not data:
            return cls()
        stamp_data = data.get("stamp", {})
        sig_data = data.get("signature", {})
        return cls(
            stamp_min_size=float(stamp_data.get("min_size", 30.0)),
            stamp_max_size=float(stamp_data.get("max_size", 180.0)),
            stamp_red_min_ratio=float(stamp_data.get("red_min_ratio", 1.45)),
            stamp_blue_min_ratio=float(stamp_data.get("blue_min_ratio", 1.35)),
            stamp_min_color_intensity=float(stamp_data.get("min_color_intensity", 0.30)),
            sig_min_width=float(sig_data.get("min_width", 30.0)),
            sig_max_width=float(sig_data.get("max_width", 350.0)),
            sig_min_height=float(sig_data.get("min_height", 15.0)),
            sig_max_height=float(sig_data.get("max_height", 160.0)),
            sig_min_page_y_ratio=float(sig_data.get("min_page_y_ratio", 0.50)),
            sig_anchor_y_ratio=float(sig_data.get("anchor_y_ratio", 0.55)),
            signature_keywords=sig_data.get("keywords") or cls().signature_keywords
        )


class LayoutDetector:
    """
    Analyzes document spatial layout and identifies signatures, stamps, tables, and figures.
    Uses adaptive color ratio filtering to remain robust across dark, faded, or uneven scans.
    """

    def __init__(self, config: Optional[LayoutConfig] = None):
        self.config = config or LayoutConfig()

    def is_stamp_color(self, color: Any) -> Optional[str]:
        """
        Determines if a given color matches a red or blue legal stamp using adaptive ratio.
        Works across dark or faded scans regardless of lighting intensity.
        """
        if not color or len(color) < 3:
            return None

        r, g, b = float(color[0]), float(color[1]), float(color[2])
        c_min = self.config.stamp_min_color_intensity

        # 1. Adaptive Red Seal Detection (R dominant over G and B)
        other_max_red = max(g, b, 0.05)
        if r >= c_min and (r / other_max_red) >= self.config.stamp_red_min_ratio:
            return "stamp_red"

        # 2. Adaptive Blue Stamp Detection (B dominant over R and G)
        other_max_blue = max(r, g, 0.05)
        if b >= c_min and (b / other_max_blue) >= self.config.stamp_blue_min_ratio:
            return "stamp_blue"

        return None

    def detect_page(self, page: fitz.Page, tables: Optional[List[OCRTable]] = None) -> List[LayoutElement]:
        """
        Detects layout elements on a given PyMuPDF Page.
        Pass the tables already extracted from the page: searching for them again is the slowest step.
        """
        elements: List[LayoutElement] = []
        page_rect = page.rect
        page_height = page_rect.height
        page_width = page_rect.width

        # 1. Detect Tables via PyMuPDF native table finder
        try:
            if tables is None:
                found = [(tab.bbox, tab.row_count, tab.col_count) for tab in page.find_tables()]
            else:
                found = [(t.bbox, len(t.rows) + 1, len(t.headers)) for t in tables if t.bbox]
            for r, row_count, col_count in found:
                elements.append(
                    LayoutElement(
                        category="table",
                        bbox=[float(r[0]), float(r[1]), float(r[2]), float(r[3])],
                        confidence=0.95,
                        description=f"Bảng biểu {row_count}x{col_count}"
                    )
                )
        except Exception:
            pass

        # 2. Detect Embedded Images / Figures
        try:
            image_list = page.get_images(full=True)
            for img_info in image_list:
                xref = img_info[0]
                rects = page.get_image_rects(xref)
                for r in rects:
                    if r.width >= 20 and r.height >= 20:
                        elements.append(
                            LayoutElement(
                                category="figure",
                                bbox=[float(r.x0), float(r.y0), float(r.x1), float(r.y1)],
                                confidence=0.90,
                                description=f"Hình ảnh / Đồ họa ({int(r.width)}x{int(r.height)})"
                            )
                        )
        except Exception:
            pass

        # 3. Detect Signatures and Stamps via Drawing Paths (Vector Curves & Adaptive Color Ratios)
        bezier_clusters: List[fitz.Rect] = []
        try:
            drawings = page.get_drawings()
            for d in drawings:
                rect = d.get("rect")
                if not rect or rect.width < 10 or rect.height < 10:
                    continue

                items = d.get("items", [])
                has_curves = any(it[0] in ("c", "v", "y") for it in items)
                color = d.get("color") or d.get("fill")

                # Detect Stamp via Adaptive Color Ratio
                stamp_type = self.is_stamp_color(color)
                w, h = rect.width, rect.height
                if stamp_type and self.config.stamp_min_size <= w <= self.config.stamp_max_size and self.config.stamp_min_size <= h <= self.config.stamp_max_size:
                    label = "Con dấu đỏ xác nhận" if stamp_type == "stamp_red" else "Con dấu xanh xác nhận"
                    elements.append(
                        LayoutElement(
                            category="stamp",
                            bbox=[float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1)],
                            confidence=0.88,
                            description=label
                        )
                    )
                elif has_curves and rect.y1 >= page_height * self.config.sig_min_page_y_ratio:
                    bezier_clusters.append(rect)

            # Consolidate overlapping bezier clusters into signature bounding boxes
            if bezier_clusters:
                merged_rect = bezier_clusters[0]
                for c in bezier_clusters[1:]:
                    merged_rect = merged_rect | c

                if (self.config.sig_min_width <= merged_rect.width <= self.config.sig_max_width and
                        self.config.sig_min_height <= merged_rect.height <= self.config.sig_max_height):
                    elements.append(
                        LayoutElement(
                            category="signature",
                            bbox=[float(merged_rect.x0), float(merged_rect.y0), float(merged_rect.x1), float(merged_rect.y1)],
                            confidence=0.85,
                            description="Chữ ký tay xác nhận"
                        )
                    )
        except Exception:
            pass

        # 4. Keyword anchor proximity check & Text discrimination
        # If someone wrote annotations, remarks, or typed text in the signature area:
        try:
            for kw in self.config.signature_keywords:
                matches = page.search_for(kw)
                for m in matches:
                    if m.y1 >= page_height * self.config.sig_anchor_y_ratio:
                        sig_zone = fitz.Rect(
                            max(0, m.x0 - 20),
                            m.y1,
                            min(page_width, m.x1 + 120),
                            min(page_height, m.y1 + 80)
                        )

                        # Inspect text actually residing within this zone
                        zone_text = page.get_text("text", clip=sig_zone).strip()

                        # Check if already covered by an identified bezier curve signature
                        has_bezier_sig = any(
                            el.category == "signature" and fitz.Rect(el.bbox).intersects(sig_zone)
                            for el in elements
                        )

                        if not has_bezier_sig:
                            # Discriminate: If there is substantial text/annotation, categorize as text annotation
                            clean_zone_text = re.sub(r"[\s_.\-:]+", " ", zone_text).strip()
                            if len(clean_zone_text) > 3 and clean_zone_text.lower() != kw.lower():
                                # Someone wrote remarks or typed specific notes in the signature zone
                                elements.append(
                                    LayoutElement(
                                        category="text",
                                        bbox=[float(sig_zone.x0), float(sig_zone.y0), float(sig_zone.x1), float(sig_zone.y1)],
                                        confidence=0.82,
                                        description=f"Ghi chú văn bản tại vị trí chữ ký: '{clean_zone_text[:35]}'"
                                    )
                                )
                            else:
                                elements.append(
                                    LayoutElement(
                                        category="signature",
                                        bbox=[float(sig_zone.x0), float(sig_zone.y0), float(sig_zone.x1), float(sig_zone.y1)],
                                        confidence=0.75,
                                        description=f"Vùng chữ ký gần '{kw}'"
                                    )
                                )
                        elif zone_text:
                            # Both a physical signature AND text notes exist together
                            clean_note = re.sub(r"[\s_.\-:]+", " ", zone_text).strip()
                            if len(clean_note) > 3 and clean_note.lower() != kw.lower():
                                elements.append(
                                    LayoutElement(
                                        category="text",
                                        bbox=[float(sig_zone.x0), float(sig_zone.y0), float(sig_zone.x1), float(sig_zone.y1)],
                                        confidence=0.85,
                                        description=f"Ghi chú đính kèm chữ ký: '{clean_note[:35]}'"
                                    )
                                )
        except Exception:
            pass

        return elements

    def clean_text_artifacts(self, text: str, elements: List[LayoutElement]) -> str:
        """
        Cleans junk text artifacts produced by OCR when scanning signatures or stamps,
        while strictly preserving legitimate text annotations at signature zones.
        """
        if not text:
            return ""

        # Remove typical signature / stamp OCR junk:
        # e.g., ~~~~~, //////, \\\\\\, ||||, random single non-alphanumeric clusters
        cleaned = re.sub(r"[~_/\\]{3,}", "", text)
        cleaned = re.sub(r"(?:[§±°•\-\|\\]\s*){4,}", "", cleaned)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()

        # Append clean semantic layout annotations if signatures or stamps are present
        annotations = []
        has_sig = any(el.category == "signature" for el in elements)
        has_stamp = any(el.category == "stamp" for el in elements)
        has_notes = [el.description for el in elements if el.category == "text" and "chữ ký" in el.description.lower()]

        if has_sig and "[Chữ ký xác nhận]" not in cleaned:
            annotations.append("> *[Tài liệu có chữ ký xác nhận hợp lệ]*")
        if has_stamp and "[Con dấu xác nhận]" not in cleaned:
            annotations.append("> *[Tài liệu có con dấu xác nhận]*")
        for note in has_notes:
            annotations.append(f"> *[{note}]*")

        if annotations:
            cleaned = cleaned + "\n\n" + "\n".join(annotations)

        return cleaned
