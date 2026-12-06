"""Layer 3 & 4: Interactive Visual Grounding, Region/Point Cropping & Context-Linked VLM Analysis."""

import base64
import io
import json
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image

from app.config import DEFAULT_VLM_MODEL
from app.core.layout_analyzer import extract_surrounding_context
from app.core.vlm_client import (
    analyze_visual_element,
    call_vlm_chat,
    resolve_api_key,
)
from app.schemas.models import VisualAnalysisResult, normalize_visual_category


def _dump_model(model_obj: Any) -> Dict[str, Any]:
    """Serialize Pydantic v1 or v2 model into a plain dict."""
    if hasattr(model_obj, "model_dump"):
        return model_obj.model_dump()
    if hasattr(model_obj, "dict"):
        return model_obj.dict()
    return dict(model_obj)


def parse_region_box(region_box: Any) -> Optional[List[int]]:
    """Parse and validate a user-selected bounding box [ymin, xmin, ymax, xmax] in 0..1000."""
    if region_box is None or region_box == "":
        return None
    if isinstance(region_box, str):
        try:
            parsed = json.loads(region_box)
        except json.JSONDecodeError as exc:
            raise ValueError(
                "Tham số region_box phải là mảng JSON 4 số [ymin, xmin, ymax, xmax] trong khoảng 0..1000."
            ) from exc
    elif isinstance(region_box, (list, tuple)):
        parsed = list(region_box)
    else:
        raise ValueError("Định dạng region_box không hợp lệ.")

    if not isinstance(parsed, list) or len(parsed) != 4:
        raise ValueError("region_box phải gồm đúng 4 tọa độ [ymin, xmin, ymax, xmax].")

    try:
        vals = [float(v) for v in parsed]
    except (TypeError, ValueError) as exc:
        raise ValueError("Các tọa độ trong region_box phải là số.") from exc

    if any(v < 0 or v > 1000 for v in vals):
        raise ValueError("Các tọa độ trong region_box phải nằm trong khoảng 0..1000.")

    ymin, xmin, ymax, xmax = [int(round(v)) for v in vals]
    if ymax < ymin:
        ymin, ymax = ymax, ymin
    if xmax < xmin:
        xmin, xmax = xmax, xmin
    if (ymax - ymin) < 5 or (xmax - xmin) < 5:
        raise ValueError("Vùng khoanh chọn quá nhỏ. Vui lòng khoanh vùng rộng hơn.")
    return [ymin, xmin, ymax, xmax]


def find_target_element(
    page: Dict[str, Any],
    click_x_pct: Optional[float] = None,
    click_y_pct: Optional[float] = None,
    element_id: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Locate matching detected visual element by ID or normalized click point (%)."""
    elements = page.get("elements", [])
    if element_id:
        for elem in elements:
            if elem.get("id") == element_id:
                return elem

    if click_x_pct is None or click_y_pct is None:
        return None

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


def _crop_by_norm_box(
    page: Dict[str, Any],
    box_norm: Sequence[int],
    pad_px: int = 12,
) -> Tuple[str, List[int]]:
    """Crop page image by normalized [ymin, xmin, ymax, xmax] box and return (base64, bbox_px)."""
    width, height = page["width"], page["height"]
    img = Image.open(io.BytesIO(page["img_bytes"])).convert("RGB")
    ymin, xmin, ymax, xmax = box_norm

    px1 = max(0, int(xmin * width / 1000.0) - pad_px)
    py1 = max(0, int(ymin * height / 1000.0) - pad_px)
    px2 = min(width, int(xmax * width / 1000.0) + pad_px)
    py2 = min(height, int(ymax * height / 1000.0) + pad_px)

    if px2 <= px1:
        px2 = min(width, px1 + 10)
    if py2 <= py1:
        py2 = min(height, py1 + 10)

    patch_img = img.crop((px1, py1, px2, py2))
    buf = io.BytesIO()
    patch_img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8"), [px1, py1, px2, py2]


def crop_local_patch(
    page: Dict[str, Any],
    click_x_pct: float,
    click_y_pct: float,
    matched_element: Optional[Dict[str, Any]] = None,
) -> str:
    """Backward-compatible helper returning base64 PNG crop for element or local point window."""
    if matched_element and matched_element.get("box_2d"):
        patch_b64, _ = _crop_by_norm_box(page, matched_element["box_2d"], pad_px=12)
        return patch_b64

    ymin = max(0, int(round((click_y_pct - 10.0) * 10.0)))
    ymax = min(1000, int(round((click_y_pct + 10.0) * 10.0)))
    xmin = max(0, int(round((click_x_pct - 12.5) * 10.0)))
    xmax = min(1000, int(round((click_x_pct + 12.5) * 10.0)))
    patch_b64, _ = _crop_by_norm_box(page, [ymin, xmin, ymax, xmax], pad_px=0)
    return patch_b64


def build_document_context(doc_info: Dict[str, Any], active_page_num: int) -> str:
    """Assemble full-document text context with active page marker."""
    parts = []
    for p in doc_info["pages"]:
        text = (p.get("text") or "").strip()
        if not text:
            continue
        suffix = " - ĐANG TƯƠNG TÁC]" if p["page_num"] == active_page_num else "]"
        parts.append(f"--- [VĂN BẢN TRANG {p['page_num']}{suffix}\n{text}\n")
    return "\n".join(parts)


def _build_markdown_table(analysis: VisualAnalysisResult) -> str:
    """Convert structured chart/map tables in raw_or_structured into Markdown table."""
    extra = analysis.raw_or_structured or {}

    chart_rows = extra.get("data_table_summary")
    if isinstance(chart_rows, list) and chart_rows:
        lines = ["| Hạng mục / Mốc | Nhóm / Chuỗi | Giá trị |", "| :--- | :--- | :--- |"]
        for row in chart_rows:
            if isinstance(row, dict):
                lbl = str(row.get("label", "")).replace("|", "/")
                grp = str(row.get("series_or_group") or "-").replace("|", "/")
                val = str(row.get("value", "")).replace("|", "/")
                lines.append(f"| {lbl} | {grp} | {val} |")
        return "\n".join(lines)

    region_rows = extra.get("regions_summary")
    if isinstance(region_rows, list) and region_rows:
        lines = ["| Khu vực / Địa bàn | Giá trị / Mức độ | Ghi chú |", "| :--- | :--- | :--- |"]
        for row in region_rows:
            if isinstance(row, dict):
                reg = str(row.get("region", "")).replace("|", "/")
                val = str(row.get("value_or_level", "")).replace("|", "/")
                note = str(row.get("note", "")).replace("|", "/")
                lines.append(f"| {reg} | {val} | {note} |")
        return "\n".join(lines)

    return ""


def _build_legacy_result(
    analysis: VisualAnalysisResult,
    target_title: str,
    context_info: Dict[str, Any],
    page_num: int,
) -> Dict[str, Any]:
    """Build backward-compatible result payload for the existing Split-Screen UI."""
    sections: List[str] = []
    if analysis.overview:
        sections.append(f"**Tổng quan:** {analysis.overview}")

    if analysis.extremes:
        ext_lines: List[str] = []
        if analysis.extremes.highest_or_best:
            hi = analysis.extremes.highest_or_best
            val_part = f" ({hi.value})" if hi.value else ""
            note_part = f" — {hi.reason_or_note}" if hi.reason_or_note else ""
            ext_lines.append(f"- **Cao nhất / Tốt nhất:** {hi.target}{val_part}{note_part}")
        if analysis.extremes.lowest_or_worst:
            lo = analysis.extremes.lowest_or_worst
            val_part = f" ({lo.value})" if lo.value else ""
            note_part = f" — {lo.reason_or_note}" if lo.reason_or_note else ""
            ext_lines.append(f"- **Thấp nhất / Kém nhất:** {lo.target}{val_part}{note_part}")
        if ext_lines:
            sections.append("**Cực trị & Xếp hạng:**\n" + "\n".join(ext_lines))

    extra = analysis.raw_or_structured or {}
    if analysis.legend_and_scale:
        sections.append(f"**Chú giải / Đơn vị & Thang đo:** {analysis.legend_and_scale}")
    trend_text = (
        analysis.trend_or_distribution
        or extra.get("trend_and_comparison")
        or extra.get("spatial_distribution")
    )
    if trend_text:
        label_trend = "Phân bố không gian" if analysis.visual_category == "map" else "Xu hướng & So sánh"
        sections.append(f"**{label_trend}:** {trend_text}")
    details_list = analysis.key_details or (
        extra.get("key_details") if isinstance(extra.get("key_details"), list) else []
    )
    if details_list:
        bullets = "\n".join(f"- {item}" for item in details_list)
        sections.append(f"**Chi tiết nổi bật:**\n{bullets}")
    if analysis.why_explanation:
        sections.append(f"**Giải thích nguyên nhân (Tại sao?):** {analysis.why_explanation}")
    if analysis.value_added:
        sections.append(f"**Thông tin hình ảnh bổ sung cho văn bản:** {analysis.value_added}")
    if analysis.user_query_answer:
        sections.append(f"**Trả lời câu hỏi bổ sung:** {analysis.user_query_answer}")

    citations: List[Dict[str, str]] = []
    if context_info.get("caption"):
        citations.append(
            {"source": f"Trang {page_num} — Caption trực tiếp", "quote": context_info["caption"]}
        )
    for idx, para in enumerate(context_info.get("nearby_paragraphs") or [], start=1):
        citations.append(
            {"source": f"Trang {page_num} — Đoạn văn lân cận #{idx}", "quote": para}
        )

    return {
        "title": target_title,
        "category": analysis.visual_category,
        "summary": analysis.overview or "Đã hoàn tất phân tích vùng trực quan.",
        "detailed_explanation": "\n\n".join(sections) or analysis.overview,
        "table_markdown": _build_markdown_table(analysis),
        "context_citations": citations,
        "important_notes": context_info.get("warning") or "",
        "structured_analysis": _dump_model(analysis),
    }


def inspect_visual_region_detailed(
    doc_info: Dict[str, Any],
    page_num: int,
    click_x: Optional[float] = None,
    click_y: Optional[float] = None,
    region_box: Any = None,
    element_id: Optional[str] = None,
    element_title: Optional[str] = None,
    visual_category: Optional[str] = None,
    interaction_mode: Optional[str] = None,
    user_query: Optional[str] = None,
    model_name: Optional[str] = None,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Run Layer 3 & 4 interactive analysis for an element box, custom region box, or click point."""
    resolve_api_key(api_key)
    resolved_model = (model_name or "").strip() or DEFAULT_VLM_MODEL
    if not resolved_model:
        raise ValueError("Thiếu tên mô hình VLM (model_name hoặc DEFAULT_VLM_MODEL).")

    if click_x is not None and not (0.0 <= click_x <= 100.0):
        raise ValueError("Tọa độ click_x phải nằm trong khoảng 0..100 (%).")
    if click_y is not None and not (0.0 <= click_y <= 100.0):
        raise ValueError("Tọa độ click_y phải nằm trong khoảng 0..100 (%).")

    parsed_region_box = parse_region_box(region_box)
    target_page = doc_info["pages"][page_num - 1]
    total_pages = len(doc_info["pages"])
    prev_text = doc_info["pages"][page_num - 2].get("text", "") if page_num > 1 else ""
    next_text = doc_info["pages"][page_num].get("text", "") if page_num < total_pages else ""

    matched_element = find_target_element(
        target_page,
        click_x_pct=click_x,
        click_y_pct=click_y,
        element_id=element_id,
    )

    # Determine interaction mode & crop bounding box (normalized 0..1000)
    if parsed_region_box is not None:
        resolved_mode = "region"
        active_box_norm = parsed_region_box
    elif matched_element and interaction_mode != "point":
        resolved_mode = "element"
        active_box_norm = matched_element["box_2d"]
    elif click_x is not None and click_y is not None:
        resolved_mode = "point"
        if matched_element and matched_element.get("box_2d"):
            # Keep the parent map/chart/image context intact while highlighting exact clicked point
            active_box_norm = matched_element["box_2d"]
        else:
            ymin = max(0, int(round((click_y - 12.0) * 10.0)))
            ymax = min(1000, int(round((click_y + 12.0) * 10.0)))
            xmin = max(0, int(round((click_x - 15.0) * 10.0)))
            xmax = min(1000, int(round((click_x + 15.0) * 10.0)))
            active_box_norm = [ymin, xmin, ymax, xmax]
    else:
        raise ValueError(
            "Vui lòng cung cấp ít nhất một trong các thông tin: element_id, region_box, hoặc tọa độ (click_x, click_y)."
        )

    patch_b64, bbox_px = _crop_by_norm_box(
        target_page,
        active_box_norm,
        pad_px=12 if resolved_mode == "element" else 6,
    )

    # Extract surrounding text context for the selected region
    if (
        resolved_mode == "element"
        and matched_element
        and isinstance(matched_element.get("surrounding_context"), dict)
    ):
        context_info = matched_element["surrounding_context"]
    else:
        context_info = extract_surrounding_context(
            page_data=target_page,
            box_2d=active_box_norm,
            prev_page_text=prev_text,
            next_page_text=next_text,
        )

    # Resolve visual category (explicit override > matched_element > default 'image')
    raw_cat = (
        visual_category
        or (matched_element.get("visual_category") if matched_element else None)
        or (matched_element.get("chart_type") if matched_element else None)
        or (matched_element.get("label") if matched_element else None)
        or "image"
    )
    resolved_category = normalize_visual_category(raw_cat)

    # Compose user_query enriched with interaction metadata (clicked point / custom region)
    query_parts: List[str] = []
    relative_click_coords: Optional[Dict[str, float]] = None
    if resolved_mode == "point" and click_x is not None and click_y is not None:
        ey1, ex1, ey2, ex2 = active_box_norm
        rel_x = ((click_x * 10.0 - ex1) / max(1.0, float(ex2 - ex1))) * 100.0
        rel_y = ((click_y * 10.0 - ey1) / max(1.0, float(ey2 - ey1))) * 100.0
        rel_x = max(0.0, min(100.0, rel_x))
        rel_y = max(0.0, min(100.0, rel_y))
        relative_click_coords = {"x": round(rel_x, 1), "y": round(rel_y, 1)}
        query_parts.append(
            f"Người dùng đã click tại điểm tọa độ (X={click_x:.1f}%, Y={click_y:.1f}% trên trang; "
            f"tương đương vị trí X={rel_x:.0f}%, Y={rel_y:.0f}% bên trong ảnh cắt). "
            "Hãy chú trọng giải thích chi tiết/khu vực/giá trị ngay tại vị trí điểm chọn này."
        )
    elif resolved_mode == "region":
        query_parts.append(
            f"Người dùng đã tự khoanh vùng [ymin={active_box_norm[0]}, xmin={active_box_norm[1]}, "
            f"ymax={active_box_norm[2]}, xmax={active_box_norm[3]}] trên Trang {page_num}."
        )
    if user_query and user_query.strip():
        query_parts.append(user_query.strip())

    combined_query = "\n".join(query_parts) if query_parts else None

    # Build surrounding context string (include clear notice when text layer is absent)
    surrounding_text = context_info.get("combined_context", "").strip()
    if not surrounding_text and context_info.get("warning"):
        surrounding_text = f"[Lưu ý hệ thống]: {context_info['warning']}"

    analysis_obj = analyze_visual_element(
        image_b64=patch_b64,
        visual_category=resolved_category,
        surrounding_context=surrounding_text,
        user_query=combined_query,
        model_name=resolved_model,
        api_key=api_key,
        temperature=0.15,
    )

    target_title = (
        element_title
        or (matched_element.get("title") if matched_element else None)
        or {
            "chart": f"Biểu đồ (Trang {page_num})",
            "map": f"Bản đồ (Trang {page_num})",
            "image": f"Hình ảnh / Sơ đồ (Trang {page_num})",
        }[resolved_category]
    )

    center_x = click_x if click_x is not None else round((active_box_norm[1] + active_box_norm[3]) / 20.0, 1)
    center_y = click_y if click_y is not None else round((active_box_norm[0] + active_box_norm[2]) / 20.0, 1)

    ymin_n, xmin_n, ymax_n, xmax_n = active_box_norm
    selected_region = {
        "mode": resolved_mode,
        "page_num": page_num,
        "page_size": {"width": target_page["width"], "height": target_page["height"]},
        "visual_category": resolved_category,
        "bbox_norm": list(active_box_norm),
        "bbox_pct": {
            "top": round(ymin_n / 10.0, 2),
            "left": round(xmin_n / 10.0, 2),
            "width": round((xmax_n - xmin_n) / 10.0, 2),
            "height": round((ymax_n - ymin_n) / 10.0, 2),
        },
        "bbox_px": bbox_px,
        "click_coords": {"x": round(center_x, 1), "y": round(center_y, 1)},
        "relative_click_coords": relative_click_coords,
        "crop_image_data": f"data:image/png;base64,{patch_b64}",
        "element": matched_element,
    }

    legacy_result = _build_legacy_result(
        analysis=analysis_obj,
        target_title=target_title,
        context_info=context_info,
        page_num=page_num,
    )

    return {
        "patch_b64": patch_b64,
        "selected_region": selected_region,
        "surrounding_context": context_info,
        "analysis": _dump_model(analysis_obj),
        "legacy_result": legacy_result,
    }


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
    """Backward-compatible wrapper returning (patch_b64, matched_element, legacy_result)."""
    detailed = inspect_visual_region_detailed(
        doc_info=doc_info,
        page_num=page_num,
        click_x=click_x,
        click_y=click_y,
        element_id=element_id,
        element_title=element_title,
        model_name=model_name,
        api_key=api_key,
    )
    return (
        detailed["patch_b64"],
        detailed["selected_region"]["element"],
        detailed["legacy_result"],
    )


def answer_followup_question(
    doc_info: Dict[str, Any],
    page_num: int,
    point_title: str,
    question: str,
    model_name: Optional[str] = None,
    api_key: Optional[str] = None,
) -> str:
    """Answer user follow-up question grounded in the full document text."""
    resolve_api_key(api_key)
    resolved_model = (model_name or "").strip() or DEFAULT_VLM_MODEL
    if not resolved_model:
        raise ValueError("Thiếu tên mô hình VLM (model_name hoặc DEFAULT_VLM_MODEL).")

    full_doc_context = build_document_context(doc_info, page_num)
    if not full_doc_context.strip():
        full_doc_context = (
            "[Lưu ý]: Tài liệu này không có lớp văn bản (ảnh đơn lẻ hoặc PDF scan). "
            "Nếu thông tin không có trong ngữ cảnh văn bản, hãy nêu rõ điều này và không bịa đặt."
        )

    prompt = (
        "Bạn là trợ lý phân tích tài liệu đa phương thức.\n"
        f"Tài liệu: {doc_info['filename']}\n"
        f"Thành phần đang xem: {point_title} (Trang {page_num})\n\n"
        f"Ngữ cảnh văn bản:\n{full_doc_context}\n\n"
        f"Câu hỏi của người dùng: \"{question}\"\n"
        "Hãy trả lời ngắn gọn, chính xác, bám sát nội dung tài liệu. "
        "Nếu văn bản không đề cập trực tiếp, hãy nêu rõ."
    )
    return call_vlm_chat(
        messages=[{"role": "user", "content": prompt}],
        model_name=resolved_model,
        api_key=api_key,
        temperature=0.2,
    )
