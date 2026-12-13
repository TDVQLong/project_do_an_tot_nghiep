"""PDF and image ingestion utilities using PyMuPDF and Pillow.

Extracts per-page rendered PNG images, plain text, spatial text_blocks normalized
to [ymin, xmin, ymax, xmax] in 0..1000, and detects missing text layers (scanned PDFs/images).
"""

import base64
import io
from typing import Any, Dict, List

import fitz  # PyMuPDF
from PIL import Image, UnidentifiedImageError

from app.config import PDF_RENDER_DPI

NO_TEXT_LAYER_WARNING = (
    "Trang/tài liệu không có lớp văn bản (ảnh đơn lẻ hoặc PDF scan); "
    "VLM sẽ phân tích chủ yếu dựa trên nội dung trực quan trên ảnh."
)


def _extract_normalized_text_blocks(page: "fitz.Page") -> List[Dict[str, Any]]:
    """Extract PDF text blocks with [ymin, xmin, ymax, xmax] normalized to 0..1000."""
    rect = page.rect
    page_w = float(rect.width) if rect.width > 0 else 1.0
    page_h = float(rect.height) if rect.height > 0 else 1.0

    blocks: List[Dict[str, Any]] = []
    for raw_block in page.get_text("blocks"):
        # Tuple format: (x0, y0, x1, y1, text, block_no, block_type)
        if len(raw_block) < 7:
            continue
        x0, y0, x1, y1, raw_text, block_no, block_type = raw_block[:7]
        if block_type != 0:  # 0 = text block
            continue
        cleaned = " ".join(str(raw_text).split()).strip()
        if not cleaned:
            continue

        ymin = max(0, min(1000, int(round(y0 * 1000.0 / page_h))))
        xmin = max(0, min(1000, int(round(x0 * 1000.0 / page_w))))
        ymax = max(0, min(1000, int(round(y1 * 1000.0 / page_h))))
        xmax = max(0, min(1000, int(round(x1 * 1000.0 / page_w))))

        blocks.append(
            {
                "block_no": int(block_no),
                "box_2d": [ymin, xmin, ymax, xmax],
                "text": cleaned,
            }
        )

    blocks.sort(key=lambda b: (b["box_2d"][0], b["box_2d"][1]))
    return blocks


def _merge_boxes(boxes: List[List[int]], pad: int = 12) -> List[List[int]]:
    """Merge overlapping or tightly adjacent [ymin, xmin, ymax, xmax] boxes."""
    merged: List[List[int]] = []
    for box in sorted(boxes, key=lambda b: (b[0], b[1])):
        y1, x1, y2, x2 = box
        did_merge = False
        for m in merged:
            my1, mx1, my2, mx2 = m
            if not (x2 + pad < mx1 or x1 - pad > mx2 or y2 + pad < my1 or y1 - pad > my2):
                m[0] = min(my1, y1)
                m[1] = min(mx1, x1)
                m[2] = max(my2, y2)
                m[3] = max(mx2, x2)
                did_merge = True
                break
        if not did_merge:
            merged.append([y1, x1, y2, x2])
    return merged


def _extract_native_visual_boxes(page: "fitz.Page") -> List[Dict[str, Any]]:
    """Extract pixel-exact [ymin, xmin, ymax, xmax] (0..1000) boxes for embedded images & vector charts."""
    rect = page.rect
    page_w = float(rect.width) if rect.width > 0 else 1.0
    page_h = float(rect.height) if rect.height > 0 else 1.0

    def _to_norm(x0: float, y0: float, x1: float, y1: float) -> List[int]:
        ymin = max(0, min(1000, int(round(y0 * 1000.0 / page_h))))
        xmin = max(0, min(1000, int(round(x0 * 1000.0 / page_w))))
        ymax = max(0, min(1000, int(round(y1 * 1000.0 / page_h))))
        xmax = max(0, min(1000, int(round(x1 * 1000.0 / page_w))))
        return [min(ymin, ymax), min(xmin, xmax), max(ymin, ymax), max(xmin, xmax)]

    img_boxes: List[List[int]] = []
    for info in page.get_image_info():
        bbox = info.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        box = _to_norm(bbox[0], bbox[1], bbox[2], bbox[3])
        bw, bh = box[3] - box[1], box[2] - box[0]
        # Ignore tiny icons/bullets and full-page background scans (>95% both axes)
        if bw < 80 or bh < 60:
            continue
        if bw > 950 and bh > 950:
            continue
        img_boxes.append(box)

    merged_imgs = _merge_boxes(img_boxes, pad=8)
    visual_boxes: List[Dict[str, Any]] = [
        {"box_2d": box, "source": "pdf_image"} for box in merged_imgs
    ]

    # Detect vector-drawn chart clusters when no embedded image covers the drawing area
    drawings = page.get_drawings()
    if len(drawings) >= 8:
        vec_boxes: List[List[int]] = []
        for drw in drawings:
            r = drw.get("rect")
            if not r:
                continue
            box = _to_norm(r.x0, r.y0, r.x1, r.y1)
            bw, bh = box[3] - box[1], box[2] - box[0]
            if (bw > 930 and bh > 930) or (bw < 3 and bh < 3):
                continue
            vec_boxes.append(box)

        for cluster in _merge_boxes(vec_boxes, pad=30):
            bw, bh = cluster[3] - cluster[1], cluster[2] - cluster[0]
            if bw < 160 or bh < 110:
                continue
            # Skip if already covered by an embedded image box
            overlaps_img = any(
                not (
                    cluster[3] < ib[1]
                    or cluster[1] > ib[3]
                    or cluster[2] < ib[0]
                    or cluster[0] > ib[2]
                )
                for ib in merged_imgs
            )
            if not overlaps_img:
                visual_boxes.append({"box_2d": cluster, "source": "pdf_vector"})

    visual_boxes.sort(key=lambda item: (item["box_2d"][0], item["box_2d"][1]))
    return visual_boxes


def extract_pages_from_bytes(
    content: bytes,
    filename: str,
    dpi: int = PDF_RENDER_DPI,
) -> List[Dict[str, Any]]:
    """Convert uploaded PDF or image bytes into normalized per-page payloads."""
    if not content:
        raise ValueError("Tệp tải lên bị rỗng (0 bytes). Vui lòng chọn tệp PDF hoặc ảnh hợp lệ.")

    is_pdf = filename.lower().endswith(".pdf")
    pages_data: List[Dict[str, Any]] = []

    if is_pdf:
        try:
            pdf_doc = fitz.open(stream=content, filetype="pdf")
        except Exception as exc:
            raise ValueError(f"Không thể mở tệp PDF '{filename}': {exc}") from exc

        total_pages = len(pdf_doc)
        if total_pages == 0:
            pdf_doc.close()
            raise ValueError(f"Tệp PDF '{filename}' không có trang nào.")

        try:
            for page_idx in range(total_pages):
                page = pdf_doc[page_idx]
                pix = page.get_pixmap(dpi=dpi)
                img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
                text = page.get_text("text").strip()
                text_blocks = _extract_normalized_text_blocks(page)
                has_text_layer = len(text) > 0 and len(text_blocks) > 0

                img_buf = io.BytesIO()
                img.save(img_buf, format="PNG")
                img_bytes = img_buf.getvalue()
                img_b64 = base64.b64encode(img_bytes).decode("utf-8")

                native_visual_boxes = _extract_native_visual_boxes(page)
                has_images = len(page.get_images(full=True)) > 0 or len(page.get_image_info()) > 0
                has_xobjects = len(page.get_xobjects()) > 0
                has_vector_graphics = len(page.get_drawings()) >= 8
                has_graphics = (
                    len(native_visual_boxes) > 0
                    or has_images
                    or has_xobjects
                    or has_vector_graphics
                    or not has_text_layer
                    or total_pages == 1
                )

                pages_data.append(
                    {
                        "page_num": page_idx + 1,
                        "width": img.width,
                        "height": img.height,
                        "text": text,
                        "text_blocks": text_blocks,
                        "has_text_layer": has_text_layer,
                        "text_layer_warning": None if has_text_layer else NO_TEXT_LAYER_WARNING,
                        "img_bytes": img_bytes,
                        "img_b64": img_b64,
                        "has_graphics": has_graphics,
                        "native_visual_boxes": native_visual_boxes,
                        "is_single_image": False,
                    }
                )
        finally:
            pdf_doc.close()
    else:
        try:
            img = Image.open(io.BytesIO(content)).convert("RGB")
        except (UnidentifiedImageError, OSError) as exc:
            raise ValueError(
                f"Không thể đọc tệp ảnh '{filename}'. Hãy đảm bảo tệp là PNG/JPG/WEBP hợp lệ."
            ) from exc

        img_buf = io.BytesIO()
        img.save(img_buf, format="PNG")
        img_bytes = img_buf.getvalue()
        img_b64 = base64.b64encode(img_bytes).decode("utf-8")

        pages_data.append(
            {
                "page_num": 1,
                "width": img.width,
                "height": img.height,
                "text": "",
                "text_blocks": [],
                "has_text_layer": False,
                "text_layer_warning": NO_TEXT_LAYER_WARNING,
                "img_bytes": img_bytes,
                "img_b64": img_b64,
                "has_graphics": True,
                "native_visual_boxes": [],
                "is_single_image": True,
            }
        )

    return pages_data
