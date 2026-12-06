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

                has_images = len(page.get_images(full=True)) > 0 or len(page.get_image_info()) > 0
                has_xobjects = len(page.get_xobjects()) > 0
                has_vector_graphics = len(page.get_drawings()) >= 8
                has_graphics = (
                    has_images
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
            }
        )

    return pages_data
