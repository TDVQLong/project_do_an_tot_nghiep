"""Unified Vision-Language Model (VLM) client via OpenRouter API."""

import json
import urllib.request
from typing import Any, Dict, List, Optional

from app.config import DEFAULT_VLM_MODEL, OPENROUTER_API_KEY, OPENROUTER_API_URL


def strip_json_fences(raw_text: str) -> str:
    """Remove optional markdown ```json ... ``` fences returned by LLMs."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```json"):
        cleaned = cleaned[7:]
    elif cleaned.startswith("```"):
        cleaned = cleaned[3:]
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    return cleaned.strip()


def resolve_api_key(api_key: Optional[str] = None) -> str:
    """Resolve API key from request override or .env configuration."""
    key = (api_key or "").strip() or OPENROUTER_API_KEY
    if not key or key == "your_openrouter_api_key_here":
        raise ValueError(
            "Thiếu OPENROUTER_API_KEY. Vui lòng cấu hình trong file .env (xem .env.example)."
        )
    return key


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

    return data["choices"][0]["message"]["content"].strip()


def call_vlm_json(
    prompt: str,
    images_b64: Optional[List[str]] = None,
    model_name: Optional[str] = None,
    api_key: Optional[str] = None,
    temperature: float = 0.1,
) -> Any:
    """Send multimodal prompt with base64 images and parse JSON response."""
    content_blocks: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
    for img_b64 in images_b64 or []:
        content_blocks.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{img_b64}"},
            }
        )

    raw_text = call_vlm_chat(
        messages=[{"role": "user", "content": content_blocks}],
        model_name=model_name,
        api_key=api_key,
        temperature=temperature,
    )
    return json.loads(strip_json_fences(raw_text))
