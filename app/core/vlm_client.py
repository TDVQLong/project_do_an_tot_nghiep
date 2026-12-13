"""Unified Vision-Language Model (VLM) client with strict separation of model roles:

1. Primary System Role (`role="primary"`):
   - Targets lightweight 1B-3B VLMs (default: `PRIMARY_VLM_MODEL=Qwen/Qwen2.5-VL-3B-Instruct`)
   - Supports optional fine-tuned LoRA adapter (`PRIMARY_VLM_LORA_ADAPTER`)
   - Uses `PRIMARY_VLM_API_URL` (e.g., local vLLM / SGLang / Ollama OpenAI-compatible server)

2. Benchmark Reference Role (`role="benchmark"`):
   - Used strictly for evaluation in `experiments/benchmark_vlms.py`
   - Uses `BENCHMARK_GEMINI_MODEL` (e.g., `gemini-2.5-flash`) via `BENCHMARK_API_URL`
   - Never used as the default model for the main production/demo application
"""

import http.client
import json
import re
import socket
import ssl
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

from app.config import (
    BENCHMARK_API_KEY,
    BENCHMARK_API_URL,
    BENCHMARK_GEMINI_MODEL,
    DEFAULT_VLM_MODEL,
    OPENROUTER_API_KEY,
    OPENROUTER_API_URL,
    PRIMARY_VLM_API_KEY,
    PRIMARY_VLM_API_URL,
    PRIMARY_VLM_LORA_ADAPTER,
    PRIMARY_VLM_MODEL,
    PROMPTS_DIR,
)
from app.schemas.models import (
    ExtremeItem,
    ExtremesSummary,
    VisualAnalysisResult,
    VisualCategory,
    normalize_visual_category,
)

ModelRole = Literal["primary", "benchmark"]

SYSTEM_PROMPT_PATH: Path = PROMPTS_DIR / "system_analyst.txt"
CATEGORY_PROMPT_PATHS: Dict[VisualCategory, Path] = {
    "chart": PROMPTS_DIR / "chart_analysis.txt",
    "map": PROMPTS_DIR / "map_analysis.txt",
    "image": PROMPTS_DIR / "image_analysis.txt",
}

_CODE_BLOCK_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")
_LOCAL_HOST_HINTS = ("127.0.0.1", "localhost", "0.0.0.0", "::1")


def _is_local_endpoint(url: str) -> bool:
    lowered = (url or "").strip().lower()
    return any(host in lowered for host in _LOCAL_HOST_HINTS)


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


def _try_json_loads(candidate: str) -> Tuple[bool, Any]:
    """Attempt standard json.loads, then retry after cleaning trailing commas."""
    if not candidate:
        return False, None
    try:
        return True, json.loads(candidate)
    except json.JSONDecodeError:
        cleaned = _TRAILING_COMMA_RE.sub(r"\1", candidate)
        if cleaned != candidate:
            try:
                return True, json.loads(cleaned)
            except json.JSONDecodeError:
                return False, None
        return False, None


def safe_parse_json(raw_text: str, allow_fallback: bool = True) -> Any:
    """Safely parse JSON from LLM output even with extra prose, unclosed fences, or trailing commas."""
    text = (raw_text or "").strip()
    if not text:
        if allow_fallback:
            return {"parse_error": True, "raw_text": ""}
        raise json.JSONDecodeError("Empty LLM response", "", 0)

    # 1. Direct parse after stripping outer fences
    ok, parsed = _try_json_loads(strip_json_fences(text))
    if ok:
        return parsed

    # 2. Extract fenced ```json ... ``` blocks embedded inside surrounding prose
    for match in _CODE_BLOCK_RE.finditer(text):
        ok, parsed = _try_json_loads(match.group(1).strip())
        if ok:
            return parsed

    # 3. Scan for the first valid JSON object or array using raw_decode (with trailing-comma repair)
    decoder = json.JSONDecoder()
    repaired_text = _TRAILING_COMMA_RE.sub(r"\1", text)
    for source_text in (text, repaired_text):
        for idx, ch in enumerate(source_text):
            if ch in ("{", "["):
                try:
                    parsed, _ = decoder.raw_decode(source_text[idx:])
                    return parsed
                except json.JSONDecodeError:
                    continue

    # 4. Last-resort slice between first '{' and last '}' (handles extra trailing text / unclosed fence)
    first_brace = repaired_text.find("{")
    last_brace = repaired_text.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        ok, parsed = _try_json_loads(repaired_text[first_brace : last_brace + 1])
        if ok:
            return parsed

    if allow_fallback:
        return {"parse_error": True, "raw_text": text}
    raise json.JSONDecodeError("Unable to extract valid JSON from VLM output", text, 0)


def resolve_api_key(
    api_key: Optional[str] = None,
    role: ModelRole = "primary",
    api_url: Optional[str] = None,
) -> str:
    """Resolve API key according to model role and target endpoint (local vs cloud)."""
    target_url = (api_url or (PRIMARY_VLM_API_URL if role == "primary" else BENCHMARK_API_URL)).strip()
    explicit = (api_key or "").strip()

    if role == "benchmark":
        key = explicit or BENCHMARK_API_KEY or OPENROUTER_API_KEY
        if not key or key == "your_openrouter_api_key_here":
            raise ValueError(
                "Thiếu BENCHMARK_API_KEY / OPENROUTER_API_KEY cho mô hình đối chứng benchmark. "
                "Vui lòng cấu hình trong file .env."
            )
        return key

    # Primary role: allow keyless access for local 1B-3B OpenAI-compatible servers (vLLM/Ollama)
    key = explicit or PRIMARY_VLM_API_KEY or OPENROUTER_API_KEY
    if _is_local_endpoint(target_url):
        if not key or key == "your_openrouter_api_key_here":
            return "local-no-key"
        return key

    if not key or key == "your_openrouter_api_key_here":
        raise ValueError(
            "Thiếu PRIMARY_VLM_API_KEY / OPENROUTER_API_KEY cho endpoint đám mây của mô hình chính. "
            "Vui lòng cấu hình trong file .env (xem .env.example)."
        )
    return key


def get_primary_vlm_config(
    model_name: Optional[str] = None,
    api_key: Optional[str] = None,
    lora_adapter: Optional[str] = None,
) -> Dict[str, Any]:
    """Resolve runtime configuration for the primary 1B-3B system VLM (+ optional LoRA adapter)."""
    resolved_model = (model_name or "").strip() or PRIMARY_VLM_MODEL or DEFAULT_VLM_MODEL
    if not resolved_model:
        raise ValueError("Thiếu PRIMARY_VLM_MODEL trong cấu hình hệ thống.")

    resolved_adapter = (lora_adapter if lora_adapter is not None else PRIMARY_VLM_LORA_ADAPTER).strip()
    resolved_url = PRIMARY_VLM_API_URL
    resolved_key = resolve_api_key(api_key=api_key, role="primary", api_url=resolved_url)

    # When a fine-tuned LoRA adapter path/name is configured on a local OpenAI-compatible server
    # (e.g. vLLM --enable-lora --lora-modules my_adapter=/path/to/lora), expose adapter metadata cleanly.
    effective_model = resolved_model
    if resolved_adapter and not model_name:
        adapter_path = Path(resolved_adapter)
        # If user points to an existing local LoRA directory or explicit adapter module name
        effective_model = resolved_adapter if not adapter_path.is_absolute() else adapter_path.name

    return {
        "role": "primary",
        "base_model": resolved_model,
        "effective_model": effective_model,
        "lora_adapter": resolved_adapter or None,
        "api_url": resolved_url,
        "api_key": resolved_key,
    }


def get_benchmark_vlm_config(
    model_name: Optional[str] = None,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Resolve runtime configuration strictly for external benchmark reference models."""
    resolved_model = (model_name or "").strip() or BENCHMARK_GEMINI_MODEL
    if not resolved_model:
        raise ValueError("Thiếu BENCHMARK_GEMINI_MODEL cho benchmark đối chứng.")

    resolved_url = BENCHMARK_API_URL or OPENROUTER_API_URL
    resolved_key = resolve_api_key(api_key=api_key, role="benchmark", api_url=resolved_url)

    return {
        "role": "benchmark",
        "base_model": resolved_model,
        "effective_model": resolved_model,
        "lora_adapter": None,
        "api_url": resolved_url,
        "api_key": resolved_key,
    }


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
            key_details=[],
            user_query_answer=None,
            raw_or_structured={"parse_error": True, "raw_text": fallback_text},
        )

    chart_type = raw_payload.get("chart_type")
    chart_type = str(chart_type).strip() or None if chart_type is not None else None

    map_type = raw_payload.get("map_type")
    map_type = str(map_type).strip() or None if map_type is not None else None

    legend_and_scale = raw_payload.get("legend_and_scale")
    legend_and_scale = str(legend_and_scale).strip() or None if legend_and_scale is not None else None

    overview = str(
        raw_payload.get("overview")
        or raw_payload.get("depicted_content")
        or raw_payload.get("summary")
        or ""
    ).strip()

    trend_or_distribution = str(
        raw_payload.get("trend_or_distribution")
        or raw_payload.get("trend_and_comparison")
        or raw_payload.get("spatial_distribution")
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

    raw_details = raw_payload.get("key_details")
    key_details: List[str] = []
    if isinstance(raw_details, list):
        key_details = [str(item).strip() for item in raw_details if str(item).strip()]
    elif isinstance(raw_details, str) and raw_details.strip():
        key_details = [raw_details.strip()]

    user_query_answer = raw_payload.get("user_query_answer")
    if user_query_answer is not None:
        user_query_answer = str(user_query_answer).strip() or None

    structured_extra: Dict[str, Any] = {}
    for extra_key in (
        "chart_type",
        "map_type",
        "legend_and_scale",
        "trend_and_comparison",
        "spatial_distribution",
        "trend_or_distribution",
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
        chart_type=chart_type,
        map_type=map_type,
        legend_and_scale=legend_and_scale,
        overview=overview,
        extremes=_coerce_extremes(raw_payload),
        trend_or_distribution=trend_or_distribution,
        why_explanation=why_explanation,
        value_added=value_added,
        key_details=key_details,
        user_query_answer=user_query_answer,
        raw_or_structured=structured_extra,
    )


_TRANSIENT_HTTP_CODES = {408, 429, 500, 502, 503, 504}


def _post_openai_compatible_chat(
    messages: List[Dict[str, Any]],
    runtime_cfg: Dict[str, Any],
    temperature: float = 0.1,
    timeout: int = 90,
    max_retries: int = 3,
) -> str:
    payload: Dict[str, Any] = {
        "model": runtime_cfg["effective_model"],
        "messages": messages,
        "temperature": temperature,
    }
    api_url = runtime_cfg["api_url"]
    headers: Dict[str, str] = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": "InteractiveDocumentAI/1.0 (Python)",
        "Connection": "close",
    }
    if "openrouter.ai" in api_url.lower():
        headers["HTTP-Referer"] = "http://127.0.0.1:8000"
        headers["X-Title"] = "Interactive Document AI"

    api_key = runtime_cfg.get("api_key", "")
    if api_key and api_key != "local-no-key":
        headers["Authorization"] = f"Bearer {api_key}"

    body_bytes = json.dumps(payload).encode("utf-8")
    last_exc: Optional[Exception] = None

    for attempt in range(max_retries + 1):
        req = urllib.request.Request(
            api_url,
            data=body_bytes,
            headers=headers,
            method="POST",
        )
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw_body = resp.read().decode("utf-8")
            print(
                f"[VLM] {runtime_cfg['effective_model']} OK in {time.time() - t0:.1f}s",
                flush=True,
            )
            data = json.loads(raw_body)
            if isinstance(data, dict) and data.get("error") and not data.get("choices"):
                err_info = data["error"]
                err_msg = err_info.get("message") if isinstance(err_info, dict) else str(err_info)
                raise RuntimeError(f"Lỗi phản hồi từ VLM API: {err_msg}")
            return (data["choices"][0]["message"].get("content") or "").strip()
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code in _TRANSIENT_HTTP_CODES and attempt < max_retries:
                time.sleep(1.5 * (2 ** attempt))
                continue
            raise
        except (TimeoutError, socket.timeout) as exc:
            # Do not retry long read timeouts 3x (prevents multi-minute UI hangs)
            print(f"[VLM] Timeout after {time.time() - t0:.1f}s: {exc}", flush=True)
            raise
        except (
            urllib.error.URLError,
            http.client.HTTPException,
            ConnectionResetError,
            ConnectionAbortedError,
            BrokenPipeError,
            ssl.SSLError,
        ) as exc:
            last_exc = exc
            if isinstance(getattr(exc, "reason", None), (TimeoutError, socket.timeout)):
                print(f"[VLM] Timeout after {time.time() - t0:.1f}s: {exc}", flush=True)
                raise
            if attempt < max_retries:
                time.sleep(1.5 * (2 ** attempt))
                continue
            raise

    if last_exc is not None:
        raise last_exc
    raise RuntimeError("Không thể gọi VLM API sau nhiều lần thử lại.")


def call_vlm_chat(
    messages: List[Dict[str, Any]],
    model_name: Optional[str] = None,
    api_key: Optional[str] = None,
    temperature: float = 0.1,
    timeout: int = 90,
    role: ModelRole = "primary",
    lora_adapter: Optional[str] = None,
) -> str:
    """Call the configured VLM endpoint (defaults strictly to primary 1B-3B system model)."""
    runtime_cfg = (
        get_benchmark_vlm_config(model_name=model_name, api_key=api_key)
        if role == "benchmark"
        else get_primary_vlm_config(model_name=model_name, api_key=api_key, lora_adapter=lora_adapter)
    )
    return _post_openai_compatible_chat(
        messages=messages,
        runtime_cfg=runtime_cfg,
        temperature=temperature,
        timeout=timeout,
    )


def call_benchmark_vlm_chat(
    messages: List[Dict[str, Any]],
    model_name: Optional[str] = None,
    api_key: Optional[str] = None,
    temperature: float = 0.1,
    timeout: int = 90,
) -> str:
    """Dedicated chat helper for the external benchmark reference model (BENCHMARK_GEMINI_MODEL)."""
    return call_vlm_chat(
        messages=messages,
        model_name=model_name,
        api_key=api_key,
        temperature=temperature,
        timeout=timeout,
        role="benchmark",
    )


def call_vlm_json(
    prompt: str,
    images_b64: Optional[List[str]] = None,
    model_name: Optional[str] = None,
    api_key: Optional[str] = None,
    temperature: float = 0.1,
    system_prompt: Optional[str] = None,
    allow_fallback: bool = False,
    role: ModelRole = "primary",
    lora_adapter: Optional[str] = None,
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
        role=role,
        lora_adapter=lora_adapter,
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
    role: ModelRole = "primary",
    lora_adapter: Optional[str] = None,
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
        role=role,
        lora_adapter=lora_adapter,
    )
    parsed = safe_parse_json(raw_text, allow_fallback=True)
    return normalize_visual_analysis(parsed, visual_category=category, raw_text=raw_text)


def analyze_visual_element_benchmark(
    image_b64: str,
    visual_category: str = "image",
    surrounding_context: str = "",
    user_query: Optional[str] = None,
    model_name: Optional[str] = None,
    api_key: Optional[str] = None,
    temperature: float = 0.1,
) -> VisualAnalysisResult:
    """Dedicated analysis entry point for the external benchmark reference model (Gemini Flash)."""
    return analyze_visual_element(
        image_b64=image_b64,
        visual_category=visual_category,
        surrounding_context=surrounding_context,
        user_query=user_query,
        model_name=model_name or BENCHMARK_GEMINI_MODEL,
        api_key=api_key,
        temperature=temperature,
        role="benchmark",
    )
