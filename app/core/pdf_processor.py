"""PDF and image ingestion utilities using PyMuPDF and Pillow."""

import base64
import io
from typing import Any, Dict, List

import fitz  # PyMuPDF
from PIL import Image

from app.config import PDF_RENDER_DPI


def extract_pages_from_bytes(content: bytes, filename: str, dpi: int = PDF_RENDER_DPI) -> List[Dict[str, Any]]:
    """Convert uploaded PDF or image bytes into normalized per-page payloads."""
    is_pdf = filename.lower().endswith(".pdf")
    pages_data: List[Dict[str, Any]] = []

    if is_pdf:
        pdf_doc = fitz.open(stream=content, filetype="pdf")
        total_pages = len(pdf_doc)
        try:
            for page_idx in range(total_pages):
                page = pdf_doc[page_idx]
                pix = page.get_pixmap(dpi=dpi)
                img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
                text = page.get_text("text").strip()

                img_buf = io.BytesIO()
                img.save(img_buf, format="PNG")
                img_bytes = img_buf.getvalue()
                img_b64 = base64.b64encode(img_bytes).decode("utf-8")

                has_graphics = (
                    len(page.get_images()) > 0
                    or (len(text) < 1200 and len(page.get_drawings()) > 0)
                    or total_pages == 1
                )

                pages_data.append(
                    {
                        "page_num": page_idx + 1,
                        "width": img.width,
                        "height": img.height,
                        "text": text,
                        "img_bytes": img_bytes,
                        "img_b64": img_b64,
                        "has_graphics": has_graphics,
                    }
                )
        finally:
            pdf_doc.close()
    else:
        img = Image.open(io.BytesIO(content)).convert("RGB")
        img_buf = io.BytesIO()
        img.save(img_buf, format="PNG")
        img_bytes = img_buf.getvalue()
        img_b64 = base64.b64encode(img_bytes).decode("utf-8")

        pages_data.append(
            {
                "page_num": 1,
                "width": img.width,
                "height": img.height,
                "text": "Tài liệu dạng ảnh đơn lẻ.",
                "img_bytes": img_bytes,
                "img_b64": img_b64,
                "has_graphics": True,
            }
        )

    return pages_data
