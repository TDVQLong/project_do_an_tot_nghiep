"""Layer 3 & 4: Interactive Visual Grounding, Chart Extraction & Context Linking."""

import base64
import io
from typing import Any, Dict, Optional, Tuple

from PIL import Image

from app.config import PROMPTS_DIR
from app.core.vlm_client import call_vlm_chat, call_vlm_json

CONTEXT_LINKING_PROMPT_PATH = PROMPTS_DIR / "context_linking.txt"


def find_target_element(
    page: Dict[str, Any],
    click_x_pct: float,
    click_y_pct: float,
    element_id: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Locate matching detected visual element by ID or normalized click point."""
    elements = page.get("elements", [])
    if element_id:
        for elem in elements:
            if elem.get("id") == element_id:
                return elem

    width, height = page["width"], page["height"]
    cx = int(click_x_pct * width / 100.0)
    cy = int(click_y_pct * height / 100.0)

    for elem in elements:
        ymin, xmin, ymax, xmax = elem.get("box_2d", [0, 0, 0, 0])
        ex1 = int(xmin * width / 1000.0)
        ey1 = int(ymin * height / 1000.0)
        ex2 = int(xmax * width / 1000.0)
        ey2 = int(ymax * height / 1000.0)
        if ex1 <= cx <= ex2 and ey1 <= cy <= ey2:
            return elem
    return None


def crop_local_patch(
    page: Dict[str, Any],
    click_x_pct: float,
    click_y_pct: float,
    matched_element: Optional[Dict[str, Any]] = None,
) -> str:
    """Crop the selected box or a local window around a freeform click point."""
    width, height = page["width"], page["height"]
    img = Image.open(io.BytesIO(page["img_bytes"])).convert("RGB")

    if matched_element:
        ymin, xmin, ymax, xmax = matched_element.get("box_2d", [0, 0, 0, 0])
        pad = 12
        px1 = max(0, int(xmin * width / 1000.0) - pad)
        py1 = max(0, int(ymin * height / 1000.0) - pad)
        px2 = min(width, int(xmax * width / 1000.0) + pad)
        py2 = min(height, int(ymax * height / 1000.0) + pad)
    else:
        cx = int(click_x_pct * width / 100.0)
        cy = int(click_y_pct * height / 100.0)
        crop_w = int(width * 0.25)
        crop_h = int(height * 0.20)
        px1 = max(0, cx - crop_w // 2)
        py1 = max(0, cy - crop_h // 2)
        px2 = min(width, cx + crop_w // 2)
        py2 = min(height, cy + crop_h // 2)

    patch_img = img.crop((px1, py1, px2, py2))
    buf = io.BytesIO()
    patch_img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def build_document_context(doc_info: Dict[str, Any], active_page_num: int) -> str:
    """Assemble full-document text context with active page marker."""
    parts = []
    for p in doc_info["pages"]:
        suffix = " - ĐANG TƯƠNG TÁC]" if p["page_num"] == active_page_num else "]"
        parts.append(f"--- [VĂN BẢN TRANG {p['page_num']}{suffix}\n{p['text']}\n")
    return "\n".join(parts)


def inspect_visual_region(
    doc_info: Dict[str, Any],
    page_num: int,
    click_x: float,
    click_y: float,
    element_id: Optional[str] = None,
    element_title: Optional[str] = None,
    model_name: Optional[str] = None,
    api_key: Optional[str] = None,
) -> Tuple[str, Optional[Dict[str, Any]], Dict[str, Any]]:
    """Run Layer 3 & 4 reasoning for a clicked box or freeform point."""
    target_page = doc_info["pages"][page_num - 1]
    matched_element = find_target_element(target_page, click_x, click_y, element_id)
    patch_b64 = crop_local_patch(target_page, click_x, click_y, matched_element)

    target_title = (
        element_title
        or (matched_element.get("title", "") if matched_element else "")
        or "Chi tiết được chọn"
    )
    elem_desc = matched_element.get("description", "") if matched_element else ""
    elem_label = matched_element.get("label", "visual_element") if matched_element else "visual_element"

    template = CONTEXT_LINKING_PROMPT_PATH.read_text(encoding="utf-8")
    prompt = template.format(
        filename=doc_info["filename"],
        page_num=page_num,
        target_title=target_title,
        elem_label=elem_label,
        elem_desc=elem_desc,
        full_doc_context=build_document_context(doc_info, page_num),
    )

    parsed_result = call_vlm_json(
        prompt=prompt,
        images_b64=[patch_b64],
        model_name=model_name,
        api_key=api_key,
        temperature=0.2,
    )
    return patch_b64, matched_element, parsed_result


def answer_followup_question(
    doc_info: Dict[str, Any],
    page_num: int,
    point_title: str,
    question: str,
    model_name: Optional[str] = None,
    api_key: Optional[str] = None,
) -> str:
    """Answer user follow-up question grounded in the full document text."""
    full_doc_context = "\n".join(
        [f"[Trang {p['page_num']}]: {p['text']}" for p in doc_info["pages"]]
    )
    prompt = (
        "Bạn là trợ lý AI hỗ trợ giải đáp tài liệu và biểu đồ.\n"
        f"Tài liệu: {doc_info['filename']}\n"
        f"Thành phần đang xem: {point_title} (Trang {page_num})\n\n"
        f"Toàn bộ văn bản:\n{full_doc_context}\n\n"
        f"Câu hỏi của người dùng: \"{question}\"\n"
        "Hãy trả lời ngắn gọn, chính xác, bám sát nội dung tài liệu."
    )
    return call_vlm_chat(
        messages=[{"role": "user", "content": prompt}],
        model_name=model_name,
        api_key=api_key,
        temperature=0.2,
    )
