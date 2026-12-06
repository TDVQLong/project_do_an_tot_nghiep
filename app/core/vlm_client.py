"""Unified Vision-Language Model (VLM) client via OpenRouter API.

Supports:
- Multimodal analysis targeted at 3 visual categories: 'chart', 'map', 'image'
- System prompt + category-specific user prompts with surrounding_context & user_query
- Safe JSON extraction with markdown fence & raw-text fallback
- Full backward compatibility with existing call_vlm_chat / call_vlm_json callers
"""

import json
import re
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from app.config import (
    DEFAULT_VLM_MODEL,
    OPENROUTER_API_KEY,
    OPENROUTER_API_URL,
    PROMPTS_DIR,
)
from app.schemas.models import (
    ExtremeItem,
    ExtremesSummary,
    VisualAnalysisResult,
    VisualCategory,
    normalize_visual_category,
)

SYSTEM_PROMPT_PATH: Path = PROMPTS_DIR / "system_analyst.txt"
CATEGORY_PROMPT_PATHS: Dict[VisualCategory, Path] = {
    "chart": PROMPTS_DIR / "chart_analysis.txt",
    "map": PROMPTS_DIR / "map_analysis.txt",
    "image": PROMPTS_DIR / "image_analysis.txt",
}

_CODE_BLOCK_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)


def strip_json_fences(raw_text: str) -> str:
    """Remove optional outer markdown ```json ... ``` fences returned by LLMs."""
    cleaned = (raw_text or "").strip()
    if cleaned.startswith("```json"):
        cleaned = cleaned[7:]
    elif cleaned.startswith("```"):
        cleaned = cleaned[3:]
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    return cleaned.strip()


def safe_parse_json(raw_text: str, allow_fallback: bool = True) -> Any:
    """Safely parse JSON from LLM output even when wrapped in prose or ```json blocks."""
    text = (raw_text or "").strip()
    if not text:
        if allow_fallback:
            return {"parse_error": True, "raw_text": ""}
        raise json.JSONDecodeError("Empty LLM response", "", 0)

    # 1. Direct parse after stripping outer fences
    candidate = strip_json_fences(text)
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        pass

    # 2. Extract fenced ```json ... ``` blocks embedded inside surrounding prose
    for match in _CODE_BLOCK_RE.finditer(text):
        block = match.group(1).strip()
        if not block:
            continue
        try:
            return json.loads(block)
        except json.JSONDecodeError:
            continue

    # 3. Scan for the first valid JSON object or array using raw_decode
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(text):
        if ch in ("{", "["):
            try:
                parsed, _ = decoder.raw_decode(text[idx:])
                return parsed
            except json.JSONDecodeError:
                continue

    if allow_fallback:
        return {"parse_error": True, "raw_text": text}
    raise json.JSONDecodeError("Unable to extract valid JSON from VLM output", text, 0)


def resolve_api_key(api_key: Optional[str] = None) -> str:
    """Resolve API key from request override or .env configuration."""
    key = (api_key or "").strip() or OPENROUTER_API_KEY
    if not key or key == "your_openrouter_api_key_here":
        raise ValueError(
            "Thiếu OPENROUTER_API_KEY. Vui lòng cấu hình trong file .env (xem .env.example)."
        )
    return key


def load_system_prompt() -> str:
    """Load the shared Multimodal Document Analyst system prompt."""
    if SYSTEM_PROMPT_PATH.exists():
        return SYSTEM_PROMPT_PATH.read_text(encoding="utf-8").strip()
    return (
        "Bạn là một trợ lý phân tích tài liệu đa phương thức (Multimodal Document Analyst). "
        "Hãy phân tích chính xác hình ảnh kết hợp ngữ cảnh văn bản, không bịa đặt số liệu "
        "và trả về đúng cấu trúc JSON được yêu cầu."
    )


def build_visual_analysis_prompt(
    visual_category: str,
    surrounding_context: str = "",
    user_query: Optional[str] = None,
) -> Tuple[VisualCategory, str]:
    """Select the prompt template matching visual_category and inject context & query."""
    category = normalize_visual_category(visual_category)
    prompt_path = CATEGORY_PROMPT_PATHS[category]
    template = prompt_path.read_text(encoding="utf-8")

    context_text = (surrounding_context or "").strip() or "Không có ngữ cảnh văn bản đi kèm."
    query_text = (user_query or "").strip() or "Không có câu hỏi bổ sung."

    prompt = (
        template.replace("{surrounding_context}", context_text)
        .replace("{user_query}", query_text)
    )
    return category, prompt


def _coerce_extreme_item(raw_item: Any) -> Optional[ExtremeItem]:
    if not raw_item:
        return None
    if isinstance(raw_item, ExtremeItem):
        return raw_item
    if isinstance(raw_item, dict):
        target = str(raw_item.get("target") or raw_item.get("label") or "").strip()
        value = raw_item.get("value")
        value_str = None if value is None else str(value).strip()
        note = str(raw_item.get("reason_or_note") or raw_item.get("note") or "").strip()
        if not target and not value_str and not note:
            return None
        return ExtremeItem(target=target, value=value_str, reason_or_note=note)
    text = str(raw_item).strip()
    return ExtremeItem(target=text) if text else None


def _coerce_extremes(payload: Dict[str, Any]) -> Optional[ExtremesSummary]:
    raw_extremes = payload.get("extremes") or payload.get("extremes_and_ranking")
    if not isinstance(raw_extremes, dict):
        return None
    highest = _coerce_extreme_item(
        raw_extremes.get("highest_or_best") or raw_extremes.get("max") or raw_extremes.get("highest")
    )
    lowest = _coerce_extreme_item(
        raw_extremes.get("lowest_or_worst") or raw_extremes.get("min") or raw_extremes.get("lowest")
    )
    if highest is None and lowest is None:
        return None
    return ExtremesSummary(highest_or_best=highest, lowest_or_worst=lowest)


def normalize_visual_analysis(
    raw_payload: Any,
    visual_category: VisualCategory,
    raw_text: str = "",
) -> VisualAnalysisResult:
    """Normalize category-specific JSON output into the unified VisualAnalysisResult schema."""
    if not isinstance(raw_payload, dict) or raw_payload.get("parse_error"):
        fallback_text = (
            str(raw_payload.get("raw_text", "")).strip()
            if isinstance(raw_payload, dict)
            else (raw_text or str(raw_payload)).strip()
        )
        return VisualAnalysisResult(
            visual_category=visual_category,
            overview=fallback_text,
            extremes=None,
            why_explanation="Không thể phân tích cú pháp JSON chuẩn từ phản hồi mô hình; xem nội dung gốc trong raw_or_structured.",
            value_added="",
            user_query_answer=None,
            raw_or_structured={"parse_error": True, "raw_text": fallback_text},
        )

    overview = str(
        raw_payload.get("overview")
        or raw_payload.get("depicted_content")
        or raw_payload.get("summary")
        or ""
    ).strip()

    why_explanation = str(
        raw_payload.get("why_explanation")
        or raw_payload.get("why_or_context_note")
        or ""
    ).strip()

    value_added = str(
        raw_payload.get("value_added")
        or raw_payload.get("value_added_to_text")
        or raw_payload.get("role_in_document")
        or raw_payload.get("information_conveyed")
        or ""
    ).strip()

    user_query_answer = raw_payload.get("user_query_answer")
    if user_query_answer is not None:
        user_query_answer = str(user_query_answer).strip() or None

    structured_extra: Dict[str, Any] = {}
    for extra_key in (
        "chart_type",
        "map_type",
        "trend_and_comparison",
        "spatial_distribution",
        "data_table_summary",
        "regions_summary",
        "depicted_content",
        "key_details",
        "information_conveyed",
        "role_in_document",
    ):
        if extra_key in raw_payload and raw_payload[extra_key] not in (None, "", []):
            structured_extra[extra_key] = raw_payload[extra_key]

    if isinstance(raw_payload.get("raw_or_structured"), dict):
        structured_extra.update(raw_payload["raw_or_structured"])

    return VisualAnalysisResult(
        visual_category=visual_category,
        overview=overview,
        extremes=_coerce_extremes(raw_payload),
        why_explanation=why_explanation,
        value_added=value_added,
        user_query_answer=user_query_answer,
        raw_or_structured=structured_extra,
    )


def call_vlm_chat(
    messages: List[Dict[str, Any]],
    model_name: Optional[str] = None,
    api_key: Optional[str] = None,
    temperature: float = 0.1,
    timeout: int = 90,
) -> str:
    """Call OpenRouter Chat Completions API and return message content string."""
    resolved_key = resolve_api_key(api_key)
    resolved_model = (model_name or "").strip() or DEFAULT_VLM_MODEL

    payload = {
        "model": resolved_model,
        "messages": messages,
        "temperature": temperature,
    }
    headers = {
        "Authorization": f"Bearer {resolved_key}",
        "Content-Type": "application/json",
    }

    req = urllib.request.Request(
        OPENROUTER_API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    return (data["choices"][0]["message"].get("content") or "").strip()


def call_vlm_json(
    prompt: str,
    images_b64: Optional[List[str]] = None,
    model_name: Optional[str] = None,
    api_key: Optional[str] = None,
    temperature: float = 0.1,
    system_prompt: Optional[str] = None,
    allow_fallback: bool = False,
) -> Any:
    """Send multimodal prompt with base64 images and parse JSON response safely."""
    content_blocks: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
    for img_b64 in images_b64 or []:
        url = img_b64 if img_b64.startswith("data:") else f"data:image/png;base64,{img_b64}"
        content_blocks.append(
            {
                "type": "image_url",
                "image_url": {"url": url},
            }
        )

    messages: List[Dict[str, Any]] = []
    if system_prompt and system_prompt.strip():
        messages.append({"role": "system", "content": system_prompt.strip()})
    messages.append({"role": "user", "content": content_blocks})

    raw_text = call_vlm_chat(
        messages=messages,
        model_name=model_name,
        api_key=api_key,
        temperature=temperature,
    )
    return safe_parse_json(raw_text, allow_fallback=allow_fallback)


def analyze_visual_element(
    image_b64: str,
    visual_category: str = "image",
    surrounding_context: str = "",
    user_query: Optional[str] = None,
    model_name: Optional[str] = None,
    api_key: Optional[str] = None,
    temperature: float = 0.1,
) -> VisualAnalysisResult:
    """Analyze a chart, map, or image with surrounding document context via multimodal VLM."""
    category, user_prompt = build_visual_analysis_prompt(
        visual_category=visual_category,
        surrounding_context=surrounding_context,
        user_query=user_query,
    )
    system_prompt = load_system_prompt()

    img_url = image_b64 if image_b64.startswith("data:") else f"data:image/png;base64,{image_b64}"
    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": user_prompt},
                {"type": "image_url", "image_url": {"url": img_url}},
            ],
        },
    ]

    raw_text = call_vlm_chat(
        messages=messages,
        model_name=model_name,
        api_key=api_key,
        temperature=temperature,
    )
    parsed = safe_parse_json(raw_text, allow_fallback=True)
    return normalize_visual_analysis(parsed, visual_category=category, raw_text=raw_text)
