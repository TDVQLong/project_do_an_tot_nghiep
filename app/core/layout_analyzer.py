"""Layer 2: Document Layout Analysis & Chart Taxonomy Detection powered by VLM."""

from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional

from app.config import MAX_LAYOUT_WORKERS, PROMPTS_DIR
from app.core.vlm_client import call_vlm_json

LAYOUT_PROMPT_PATH = PROMPTS_DIR / "layout_detection.txt"


def detect_page_layout(
    image_b64: str,
    page_num: int,
    model_name: Optional[str] = None,
    api_key: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Detect and classify charts, diagrams, maps, and seals on a single page."""
    template = LAYOUT_PROMPT_PATH.read_text(encoding="utf-8")
    prompt = template.format(page_num=page_num)

    try:
        elements = call_vlm_json(
            prompt=prompt,
            images_b64=[image_b64],
            model_name=model_name,
            api_key=api_key,
            temperature=0.1,
        )
        return elements if isinstance(elements, list) else []
    except Exception as exc:
        print(f"[!] Lỗi phát hiện bố cục trang {page_num}: {exc}")
        return []


def analyze_document_pages(
    pages_data: List[Dict[str, Any]],
    model_name: Optional[str] = None,
    api_key: Optional[str] = None,
) -> Dict[int, List[Dict[str, Any]]]:
    """Run Layer 2 VLM layout detection concurrently across graphic-bearing pages."""

    def _process(page: Dict[str, Any]):
        if page.get("has_graphics", True):
            elems = detect_page_layout(
                image_b64=page["img_b64"],
                page_num=page["page_num"],
                model_name=model_name,
                api_key=api_key,
            )
        else:
            elems = []
        return page["page_num"], elems

    with ThreadPoolExecutor(max_workers=MAX_LAYOUT_WORKERS) as executor:
        return dict(executor.map(_process, pages_data))
