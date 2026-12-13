"""Layer 2: Document Layout Analysis, Chart Taxonomy Detection & Spatial Context Linking."""

import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Sequence

from app.config import DEFAULT_VLM_MODEL, MAX_LAYOUT_WORKERS, PROMPTS_DIR
from app.core.pdf_processor import NO_TEXT_LAYER_WARNING
from app.core.vlm_client import call_vlm_json, resolve_api_key
from app.schemas.models import normalize_visual_category

LAYOUT_PROMPT_PATH = PROMPTS_DIR / "layout_detection.txt"

_CAPTION_PATTERN = re.compile(
    r"^(hình|hinh|biểu đồ|bieu do|sơ đồ|so do|bản đồ|ban do|bảng|bang|figure|fig\.|chart|map|diagram|cách\s+\d+)\b",
    re.IGNORECASE,
)

_CAUSAL_OR_REF_PATTERN = re.compile(
    r"\b(nguyên nhân|nguyen nhan|lý do|ly do|bởi vì|boi vi|nhờ|nho|do đó|do do|dẫn đến|dan den|"
    r"nhận định|nhan dinh|kết luận|ket luan|đánh giá|danh gia|phân tích|phan tich|xu hướng|xu huong|"
    r"cao nhất|cao nhat|thấp nhất|thap nhat|tăng mạnh|tang manh|giảm mạnh|giam manh|"
    r"hình\s*\d+|hinh\s*\d+|biểu đồ\s*\d*|bieu do\s*\d*|bản đồ|ban do|sơ đồ|so do|"
    r"figure\s*\d+|fig\.\s*\d+|chart\s*\d*|because|due to|driven by|reason)\b",
    re.IGNORECASE,
)


_MAP_HINT_RE = re.compile(
    r"\b(bản đồ|ban do|map|choropleth|phân bố không gian|địa lý|khu vực|tỉnh thành|mật độ)\b",
    re.IGNORECASE,
)
_CHART_TYPE_HINTS = (
    (re.compile(r"\b(grouped\s*bar|cột\s*ghép|cot\s*ghep)\b", re.IGNORECASE), "grouped_bar_chart", "Grouped Bar Chart"),
    (re.compile(r"\b(stacked\s*bar|cột\s*chồng|cot\s*chong)\b", re.IGNORECASE), "stacked_bar_chart", "Stacked Bar Chart"),
    (re.compile(r"\b(bar\s*chart|biểu đồ cột|bieu do cot)\b", re.IGNORECASE), "bar_chart", "Bar Chart"),
    (re.compile(r"\b(line\s*chart|biểu đồ đường|bieu do duong|biến động|bien dong)\b", re.IGNORECASE), "line_chart", "Line Chart"),
    (re.compile(r"\b(pie\s*chart|donut|biểu đồ tròn|bieu do tron|tỷ trọng|ty trong|cơ cấu|co cau)\b", re.IGNORECASE), "pie_chart", "Pie Chart"),
    (re.compile(r"\b(area\s*chart|biểu đồ miền|bieu do mien)\b", re.IGNORECASE), "area_chart", "Area Chart"),
    (re.compile(r"\b(scatter|phân tán|phan tan)\b", re.IGNORECASE), "scatter_plot", "Scatter Plot"),
    (re.compile(r"\b(biểu đồ|bieu do|chart|tăng trưởng|tang truong|doanh thu|thống kê|thong ke)\b", re.IGNORECASE), "chart", "Chart"),
)
_DIAGRAM_HINT_RE = re.compile(
    r"\b(sơ đồ|so do|quy trình|quy trinh|kiến trúc|kien truc|diagram|flowchart|hướng dẫn|huong dan|con dấu|chữ ký)\b",
    re.IGNORECASE,
)


def _infer_metadata_from_context(
    context_info: Dict[str, Any],
    page_num: int,
    idx: int,
    source: str,
) -> Dict[str, Any]:
    """Infer visual_category, label, chart_type, and title from caption & nearby paragraphs."""
    caption = (context_info.get("caption") or "").strip()
    nearby = " ".join(context_info.get("nearby_paragraphs") or [])
    probe_primary = caption or nearby[:260]
    probe_all = f"{caption} {nearby[:320]}".strip()

    visual_cat = "image"
    label = "diagram" if _DIAGRAM_HINT_RE.search(probe_all) else "image"
    chart_type: Optional[str] = None

    if _MAP_HINT_RE.search(probe_primary):
        visual_cat = "map"
        label = "map"
    else:
        for pat, lbl, ctype in _CHART_TYPE_HINTS:
            if pat.search(probe_primary):
                visual_cat = "chart"
                label = lbl
                chart_type = ctype
                break
        if visual_cat == "image" and not _DIAGRAM_HINT_RE.search(probe_primary):
            if _MAP_HINT_RE.search(probe_all):
                visual_cat = "map"
                label = "map"
            else:
                for pat, lbl, ctype in _CHART_TYPE_HINTS:
                    if pat.search(probe_all):
                        visual_cat = "chart"
                        label = lbl
                        chart_type = ctype
                        break

    title = caption[:120] if caption else f"Thành phần trực quan #{idx} (Trang {page_num})"
    if source == "pdf_vector" and visual_cat == "image" and not _DIAGRAM_HINT_RE.search(probe_all):
        visual_cat = "chart"
        label = "chart"
        chart_type = chart_type or "Chart"

    desc = (
        f"Phát hiện chính xác từ cấu trúc PDF ({'ảnh nhúng' if source == 'pdf_image' else 'đồ họa vector'}). "
        "Bấm trực tiếp để VLM phân tích chi tiết kèm ngữ cảnh xung quanh."
    )
    return {
        "type": "freeform" if visual_cat == "map" else "box",
        "label": label,
        "chart_type": chart_type,
        "visual_category": visual_cat,
        "title": title,
        "description": desc,
    }


def _normalize_vlm_box(box: Sequence[Any]) -> Optional[List[int]]:
    """Clamp VLM bounding box and reject tiny degenerate boxes; rescale 0..100 boxes to 0..1000."""
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    try:
        raw_vals = [float(v) for v in box]
    except (TypeError, ValueError):
        return None
    # Some 1B-3B VLMs output percentage coordinates (0..100) instead of 0..1000
    if max(raw_vals) <= 100.0 and min(raw_vals) >= 0.0 and (max(raw_vals) - min(raw_vals)) >= 8.0:
        raw_vals = [v * 10.0 for v in raw_vals]
    clamped = _clamp_box(raw_vals)
    bw, bh = clamped[3] - clamped[1], clamped[2] - clamped[0]
    if bw < 60 or bh < 60:
        return None
    return clamped


def _clamp_box(box: Sequence[Any]) -> List[int]:
    """Clamp [ymin, xmin, ymax, xmax] to valid normalized integers in 0..1000."""
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return [0, 0, 1000, 1000]
    vals = [max(0, min(1000, int(round(float(v))))) for v in box]
    ymin, xmin, ymax, xmax = vals
    if ymax < ymin:
        ymin, ymax = ymax, ymin
    if xmax < xmin:
        xmin, xmax = xmax, xmin
    return [ymin, xmin, ymax, xmax]


def _vertical_distance(box_a: Sequence[int], box_b: Sequence[int]) -> int:
    """Compute vertical gap between two [ymin, xmin, ymax, xmax] boxes (0 if overlapping)."""
    ay1, _, ay2, _ = box_a
    by1, _, by2, _ = box_b
    if ay2 < by1:
        return by1 - ay2
    if by2 < ay1:
        return ay1 - by2
    return 0


def _horizontal_overlap_ratio(box_a: Sequence[int], box_b: Sequence[int]) -> float:
    """Return horizontal overlap ratio relative to the narrower box."""
    _, ax1, _, ax2 = box_a
    _, bx1, _, bx2 = box_b
    overlap = max(0, min(ax2, bx2) - max(ax1, bx1))
    min_w = max(1, min(ax2 - ax1, bx2 - bx1))
    return overlap / float(min_w)


def _is_inside(inner: Sequence[int], outer: Sequence[int], margin: int = 8) -> bool:
    """Check if inner box lies mostly inside outer box (e.g., text embedded inside a chart)."""
    iy1, ix1, iy2, ix2 = inner
    oy1, ox1, oy2, ox2 = outer
    return (
        iy1 >= oy1 - margin
        and ix1 >= ox1 - margin
        and iy2 <= oy2 + margin
        and ix2 <= ox2 + margin
    )


def extract_surrounding_context(
    page_data: Dict[str, Any],
    box_2d: Sequence[int],
    prev_page_text: str = "",
    next_page_text: str = "",
    max_paragraphs: int = 5,
) -> Dict[str, Any]:
    """Extract caption and nearby/causal paragraphs spatially linked to a detected visual region."""
    target_box = _clamp_box(box_2d)
    text_blocks: List[Dict[str, Any]] = page_data.get("text_blocks") or []
    page_text = (page_data.get("text") or "").strip()
    has_text_layer = bool(page_data.get("has_text_layer", bool(page_text)))

    caption = ""
    caption_box: Optional[List[int]] = None
    nearby_paragraphs: List[str] = []
    context_blocks: List[Dict[str, Any]] = []
    warning = page_data.get("text_layer_warning")

    if text_blocks:
        # Exclude blocks fully contained inside the visual box itself
        outside_blocks = [
            blk for blk in text_blocks if not _is_inside(blk["box_2d"], target_box)
        ]
        candidate_blocks = outside_blocks or text_blocks

        # 1. Detect best caption candidate (closest matching caption pattern or short adjacent line)
        best_caption_idx: Optional[int] = None
        best_caption_score = float("inf")
        for idx, blk in enumerate(candidate_blocks):
            vdist = _vertical_distance(blk["box_2d"], target_box)
            hoverlap = _horizontal_overlap_ratio(blk["box_2d"], target_box)
            txt = blk["text"]
            is_pattern_match = bool(_CAPTION_PATTERN.match(txt))
            if is_pattern_match and vdist <= 180:
                score = vdist - (50 if hoverlap > 0.2 else 0)
                if score < best_caption_score:
                    best_caption_score = score
                    best_caption_idx = idx
            elif vdist <= 65 and hoverlap > 0.25 and len(txt) <= 180 and best_caption_idx is None:
                best_caption_score = vdist + 50
                best_caption_idx = idx

        if best_caption_idx is not None:
            caption = candidate_blocks[best_caption_idx]["text"]
            caption_box = list(candidate_blocks[best_caption_idx]["box_2d"])
            context_blocks.append(
                {
                    "role": "caption",
                    "box_2d": caption_box,
                    "text": caption,
                }
            )

        # 2. Score remaining blocks by spatial proximity + bonus for causal/reference explanations ("tại sao")
        scored_blocks = []
        for idx, blk in enumerate(candidate_blocks):
            if idx == best_caption_idx:
                continue
            vdist = _vertical_distance(blk["box_2d"], target_box)
            is_causal_or_ref = bool(_CAUSAL_OR_REF_PATTERN.search(blk["text"]))
            effective_dist = max(0, vdist - (160 if is_causal_or_ref else 0))
            scored_blocks.append((effective_dist, vdist, idx, is_causal_or_ref, blk))

        near_blocks = [item for item in scored_blocks if item[1] <= 450 or item[3]]
        if not near_blocks:
            near_blocks = sorted(scored_blocks, key=lambda x: x[0])[:max_paragraphs]
        else:
            near_blocks = sorted(near_blocks, key=lambda x: x[0])[:max_paragraphs]

        # Restore natural top-to-bottom reading order
        near_blocks.sort(key=lambda x: x[2])
        for _, _, _, is_causal_or_ref, blk in near_blocks:
            nearby_paragraphs.append(blk["text"])
            context_blocks.append(
                {
                    "role": "causal_or_reference" if is_causal_or_ref else "nearby_paragraph",
                    "box_2d": list(blk["box_2d"]),
                    "text": blk["text"],
                }
            )

    elif page_text:
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", page_text) if p.strip()]
        nearby_paragraphs = paragraphs[:max_paragraphs]
        for para in nearby_paragraphs:
            context_blocks.append({"role": "nearby_paragraph", "box_2d": None, "text": para})

    # Build combined context string ready for VLM consumption
    context_sections: List[str] = []
    if caption:
        context_sections.append(f"[Caption / Tiêu đề trực tiếp]: {caption}")
    if nearby_paragraphs:
        joined = "\n".join(nearby_paragraphs)
        context_sections.append(f"[Đoạn văn bản lân cận & dẫn chiếu trên Trang {page_data.get('page_num', 1)}]:\n{joined}")
    if prev_page_text.strip():
        snippet_prev = prev_page_text.strip()[-900:]
        context_sections.append(f"[Ngữ cảnh cuối trang trước]:\n{snippet_prev}")
    if next_page_text.strip():
        snippet_next = next_page_text.strip()[:700]
        context_sections.append(f"[Ngữ cảnh đầu trang sau]:\n{snippet_next}")

    if not has_text_layer and not context_sections:
        warning = warning or NO_TEXT_LAYER_WARNING

    return {
        "page_num": page_data.get("page_num", 1),
        "caption": caption,
        "caption_box": caption_box,
        "nearby_paragraphs": nearby_paragraphs,
        "context_blocks": context_blocks,
        "combined_context": "\n\n".join(context_sections),
        "has_text_layer": has_text_layer,
        "warning": warning,
    }


def _validate_model_and_key(model_name: Optional[str], api_key: Optional[str]) -> str:
    """Validate API key and model name upfront so missing config surfaces clearly."""
    resolve_api_key(api_key)
    resolved_model = (model_name or "").strip() or DEFAULT_VLM_MODEL
    if not resolved_model:
        raise ValueError("Thiếu tên mô hình VLM (DEFAULT_VLM_MODEL hoặc tham số model_name).")
    return resolved_model


def detect_page_layout(
    image_b64: str,
    page_num: int,
    model_name: Optional[str] = None,
    api_key: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Detect and classify charts, diagrams, maps, and seals on a single page."""
    resolved_model = _validate_model_and_key(model_name, api_key)
    template = LAYOUT_PROMPT_PATH.read_text(encoding="utf-8")
    prompt = template.format(page_num=page_num)

    elements = call_vlm_json(
        prompt=prompt,
        images_b64=[image_b64],
        model_name=resolved_model,
        api_key=api_key,
        temperature=0.1,
        allow_fallback=True,
    )
    if isinstance(elements, dict):
        if elements.get("parse_error"):
            return []
        for wrapper_key in ("elements", "items", "objects", "charts", "detections", "results"):
            if isinstance(elements.get(wrapper_key), list):
                elements = elements[wrapper_key]
                break
        else:
            if "box_2d" in elements:
                elements = [elements]
            else:
                return []
    if not isinstance(elements, list):
        return []

    normalized: List[Dict[str, Any]] = []
    for idx, raw_elem in enumerate(elements, start=1):
        if not isinstance(raw_elem, dict):
            continue
        norm_box = _normalize_vlm_box(raw_elem.get("box_2d"))
        if norm_box is None:
            continue
        label = str(raw_elem.get("label") or "image").strip()
        chart_type = raw_elem.get("chart_type")
        visual_cat = normalize_visual_category(chart_type or label)
        elem_type = str(raw_elem.get("type") or ("freeform" if visual_cat == "map" else "box")).strip()
        normalized.append(
            {
                "id": str(raw_elem.get("id") or f"elem_{page_num}_{idx}"),
                "type": elem_type,
                "label": label,
                "chart_type": chart_type,
                "visual_category": visual_cat,
                "title": str(raw_elem.get("title") or "").strip(),
                "box_2d": norm_box,
                "description": str(raw_elem.get("description") or "").strip(),
            }
        )
    return normalized


def analyze_document_pages(
    pages_data: List[Dict[str, Any]],
    model_name: Optional[str] = None,
    api_key: Optional[str] = None,
) -> Dict[int, List[Dict[str, Any]]]:
    """Run Hybrid Layer 2 layout detection (PDF-native geometry first, VLM fallback) + context linking."""
    resolved_model = _validate_model_and_key(model_name, api_key)
    total_pages = len(pages_data)

    # Identify pages that still need VLM layout detection (scanned PDFs / standalone images)
    vlm_needed_pages = [
        page
        for page in pages_data
        if not (page.get("native_visual_boxes") or [])
        and page.get("has_graphics", True)
        and (not page.get("has_text_layer", True) or page.get("is_single_image", False))
    ]

    def _process_vlm(page: Dict[str, Any]):
        elems = detect_page_layout(
            image_b64=page["img_b64"],
            page_num=page["page_num"],
            model_name=resolved_model,
            api_key=api_key,
        )
        # Standalone image fallback: guarantee full-image clickable box if 3B VLM returns empty/tiny boxes
        if not elems and page.get("is_single_image", False):
            elems = [
                {
                    "id": f"elem_{page['page_num']}_1",
                    "type": "box",
                    "label": "chart_or_visual",
                    "chart_type": None,
                    "visual_category": "chart",
                    "title": "Toàn bộ hình ảnh / biểu đồ tải lên",
                    "box_2d": [15, 15, 985, 985],
                    "description": "Bấm trực tiếp vào hình để VLM phân tích chi tiết (hoặc dùng Khoanh vùng).",
                }
            ]
        return page["page_num"], elems

    vlm_results: Dict[int, List[Dict[str, Any]]] = {}
    if vlm_needed_pages:
        with ThreadPoolExecutor(max_workers=MAX_LAYOUT_WORKERS) as executor:
            vlm_results = dict(executor.map(_process_vlm, vlm_needed_pages))

    enriched_results: Dict[int, List[Dict[str, Any]]] = {}
    for idx, page in enumerate(pages_data):
        p_num = page["page_num"]
        prev_text = pages_data[idx - 1].get("text", "") if idx > 0 else ""
        next_text = pages_data[idx + 1].get("text", "") if idx + 1 < total_pages else ""

        native_boxes = page.get("native_visual_boxes") or []
        if native_boxes:
            page_elems: List[Dict[str, Any]] = []
            for e_idx, nb in enumerate(native_boxes, start=1):
                box_2d = _clamp_box(nb["box_2d"])
                ctx = extract_surrounding_context(
                    page_data=page,
                    box_2d=box_2d,
                    prev_page_text=prev_text,
                    next_page_text=next_text,
                )
                meta = _infer_metadata_from_context(
                    context_info=ctx,
                    page_num=p_num,
                    idx=e_idx,
                    source=nb.get("source", "pdf_image"),
                )
                page_elems.append(
                    {
                        "id": f"elem_{p_num}_{e_idx}",
                        "type": meta["type"],
                        "label": meta["label"],
                        "chart_type": meta["chart_type"],
                        "visual_category": meta["visual_category"],
                        "title": meta["title"],
                        "box_2d": box_2d,
                        "description": meta["description"],
                        "surrounding_context": ctx,
                    }
                )
            enriched_results[p_num] = page_elems
        else:
            page_elems = vlm_results.get(p_num, [])
            for elem in page_elems:
                elem["surrounding_context"] = extract_surrounding_context(
                    page_data=page,
                    box_2d=elem["box_2d"],
                    prev_page_text=prev_text,
                    next_page_text=next_text,
                )
            enriched_results[p_num] = page_elems

    return enriched_results
