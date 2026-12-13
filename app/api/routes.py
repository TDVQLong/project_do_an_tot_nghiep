"""REST API endpoints for document ingestion, layout analysis, and interactive visual grounding."""

import http.client
import socket
import ssl
import urllib.error
import uuid
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, File, Form, HTTPException, Response, UploadFile
from fastapi.responses import JSONResponse

from app.config import DEFAULT_VLM_MODEL
from app.core.layout_analyzer import analyze_document_pages
from app.core.pdf_processor import extract_pages_from_bytes
from app.core.visual_grounding import (
    answer_followup_question,
    inspect_visual_region_detailed,
)

router = APIRouter(prefix="/api", tags=["document-ai"])

# In-memory cache for active document sessions (Layer 5 prototype)
DOCUMENTS_CACHE: Dict[str, Dict[str, Any]] = {}


def _error_response(exc: Exception) -> JSONResponse:
    """Convert known validation, auth, and upstream VLM errors into clear HTTP JSON responses."""
    if isinstance(exc, ValueError):
        return JSONResponse(
            {"success": False, "error_type": "validation_error", "error": str(exc)},
            status_code=400,
        )
    if isinstance(exc, urllib.error.HTTPError):
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="ignore")[:300]
        except Exception:
            detail = str(exc.reason)
        if exc.code == 401:
            msg = "API key OpenRouter không hợp lệ hoặc đã bị thu hồi (HTTP 401). Vui lòng kiểm tra OPENROUTER_API_KEY."
            status = 401
        elif exc.code in (402, 429):
            msg = f"Tài khoản OpenRouter hết hạn mức hoặc bị giới hạn tốc độ (HTTP {exc.code})."
            status = exc.code
        elif exc.code == 404:
            msg = f"Mô hình VLM không tồn tại hoặc không còn hỗ trợ trên OpenRouter (HTTP 404): {detail}"
            status = 400
        else:
            msg = f"Lỗi từ OpenRouter API (HTTP {exc.code}): {detail}"
            status = 502
        return JSONResponse(
            {"success": False, "error_type": "upstream_vlm_error", "error": msg},
            status_code=status,
        )
    if isinstance(
        exc,
        (
            urllib.error.URLError,
            http.client.HTTPException,
            ConnectionError,
            TimeoutError,
            socket.timeout,
            ssl.SSLError,
        ),
    ):
        reason = getattr(exc, "reason", None) or str(exc)
        return JSONResponse(
            {
                "success": False,
                "error_type": "network_error",
                "error": (
                    f"Không thể kết nối tới VLM API (đã tự động thử lại): {reason}. "
                    "Hãy kiểm tra kết nối mạng/VPN hoặc thử tải lại."
                ),
            },
            status_code=502,
        )
    return JSONResponse(
        {"success": False, "error_type": "internal_error", "error": str(exc)},
        status_code=500,
    )


@router.post("/upload-document")
async def upload_document(
    file: UploadFile = File(...),
    model_name: Optional[str] = Form(DEFAULT_VLM_MODEL),
    api_key: Optional[str] = Form(None),
):
    """Ingest PDF/image, extract text blocks + text layer status, and run VLM layout detection."""
    try:
        content = await file.read()
        filename = file.filename or "document.pdf"
        doc_id = f"doc_{uuid.uuid4().hex[:8]}"

        pages_data = extract_pages_from_bytes(content, filename)
        detection_results = analyze_document_pages(
            pages_data=pages_data,
            model_name=model_name,
            api_key=api_key,
        )

        cached_pages: List[Dict[str, Any]] = []
        response_pages: List[Dict[str, Any]] = []
        warnings: List[str] = []
        total_elements = 0

        for p in pages_data:
            p_num = p["page_num"]
            elems = detection_results.get(p_num, [])
            total_elements += len(elems)
            if p.get("text_layer_warning"):
                warnings.append(f"Trang {p_num}: {p['text_layer_warning']}")

            cached_pages.append(
                {
                    "page_num": p_num,
                    "width": p["width"],
                    "height": p["height"],
                    "text": p["text"],
                    "text_blocks": p.get("text_blocks", []),
                    "has_text_layer": p.get("has_text_layer", False),
                    "text_layer_warning": p.get("text_layer_warning"),
                    "img_bytes": p["img_bytes"],
                    "elements": elems,
                }
            )
            response_pages.append(
                {
                    "page_num": p_num,
                    "width": p["width"],
                    "height": p["height"],
                    "has_text_layer": p.get("has_text_layer", False),
                    "text_layer_warning": p.get("text_layer_warning"),
                    "text_preview": p["text"][:300] + ("..." if len(p["text"]) > 300 else ""),
                    "elements_count": len(elems),
                    "elements": elems,
                }
            )

        has_any_text_layer = any(p["has_text_layer"] for p in cached_pages)

        DOCUMENTS_CACHE[doc_id] = {
            "doc_id": doc_id,
            "filename": filename,
            "total_pages": len(pages_data),
            "has_text_layer": has_any_text_layer,
            "pages": cached_pages,
            "total_elements": total_elements,
        }

        return JSONResponse(
            {
                "success": True,
                "doc_id": doc_id,
                "filename": filename,
                "total_pages": len(pages_data),
                "total_elements": total_elements,
                "has_text_layer": has_any_text_layer,
                "warnings": warnings,
                "pages": response_pages,
            }
        )
    except Exception as exc:
        return _error_response(exc)


@router.get("/document/{doc_id}/page/{page_num}/image")
async def get_page_image(doc_id: str, page_num: int):
    """Serve rendered PNG image of a specific document page."""
    if doc_id not in DOCUMENTS_CACHE:
        raise HTTPException(status_code=404, detail="Không tìm thấy tài liệu")
    doc_info = DOCUMENTS_CACHE[doc_id]
    if page_num < 1 or page_num > len(doc_info["pages"]):
        raise HTTPException(status_code=404, detail="Không tìm thấy trang")
    return Response(content=doc_info["pages"][page_num - 1]["img_bytes"], media_type="image/png")


async def _handle_region_inspection(
    doc_id: str,
    page_num: int,
    click_x: Optional[float],
    click_y: Optional[float],
    region_box: Optional[str],
    element_id: Optional[str],
    element_title: Optional[str],
    visual_category: Optional[str],
    interaction_mode: Optional[str],
    user_query: Optional[str],
    model_name: Optional[str],
    api_key: Optional[str],
) -> JSONResponse:
    try:
        if doc_id not in DOCUMENTS_CACHE:
            return JSONResponse(
                {"success": False, "error_type": "not_found", "error": "Tài liệu không tồn tại hoặc đã hết phiên."},
                status_code=404,
            )

        doc_info = DOCUMENTS_CACHE[doc_id]
        if page_num < 1 or page_num > len(doc_info["pages"]):
            return JSONResponse(
                {"success": False, "error_type": "not_found", "error": f"Số trang {page_num} không hợp lệ."},
                status_code=404,
            )

        detailed = inspect_visual_region_detailed(
            doc_info=doc_info,
            page_num=page_num,
            click_x=click_x,
            click_y=click_y,
            region_box=region_box,
            element_id=element_id,
            element_title=element_title,
            visual_category=visual_category,
            interaction_mode=interaction_mode,
            user_query=user_query,
            model_name=model_name,
            api_key=api_key,
        )

        selected_region = detailed["selected_region"]
        return JSONResponse(
            {
                "success": True,
                # Structured multimodal response fields
                "selected_region": selected_region,
                "surrounding_context": detailed["surrounding_context"],
                "analysis": detailed["analysis"],
                # Backward-compatible fields for existing frontend viewer.js
                "page_num": page_num,
                "click_coords": selected_region["click_coords"],
                "patch_b64": f"data:image/png;base64,{detailed['patch_b64']}",
                "element": selected_region["element"],
                "result": detailed["legacy_result"],
            }
        )
    except Exception as exc:
        return _error_response(exc)


@router.post("/inspect-point")
async def inspect_point(
    doc_id: str = Form(...),
    page_num: int = Form(...),
    click_x: Optional[float] = Form(None),
    click_y: Optional[float] = Form(None),
    region_box: Optional[str] = Form(None),
    element_id: Optional[str] = Form(None),
    element_title: Optional[str] = Form(None),
    visual_category: Optional[str] = Form(None),
    interaction_mode: Optional[str] = Form(None),
    user_query: Optional[str] = Form(None),
    model_name: Optional[str] = Form(DEFAULT_VLM_MODEL),
    api_key: Optional[str] = Form(None),
):
    """Run Layer 3 & 4 context-linked VLM analysis for a clicked box, freeform point, or custom region."""
    return await _handle_region_inspection(
        doc_id=doc_id,
        page_num=page_num,
        click_x=click_x,
        click_y=click_y,
        region_box=region_box,
        element_id=element_id,
        element_title=element_title,
        visual_category=visual_category,
        interaction_mode=interaction_mode,
        user_query=user_query,
        model_name=model_name,
        api_key=api_key,
    )


@router.post("/analyze-region")
async def analyze_region(
    doc_id: str = Form(...),
    page_num: int = Form(...),
    click_x: Optional[float] = Form(None),
    click_y: Optional[float] = Form(None),
    region_box: Optional[str] = Form(None),
    element_id: Optional[str] = Form(None),
    element_title: Optional[str] = Form(None),
    visual_category: Optional[str] = Form(None),
    interaction_mode: Optional[str] = Form(None),
    user_query: Optional[str] = Form(None),
    model_name: Optional[str] = Form(DEFAULT_VLM_MODEL),
    api_key: Optional[str] = Form(None),
):
    """Alias endpoint for explicit region/point visual analysis with surrounding context."""
    return await _handle_region_inspection(
        doc_id=doc_id,
        page_num=page_num,
        click_x=click_x,
        click_y=click_y,
        region_box=region_box,
        element_id=element_id,
        element_title=element_title,
        visual_category=visual_category,
        interaction_mode=interaction_mode,
        user_query=user_query,
        model_name=model_name,
        api_key=api_key,
    )


@router.post("/ask-point")
async def ask_point(
    doc_id: str = Form(...),
    page_num: int = Form(...),
    point_title: str = Form(...),
    question: str = Form(...),
    model_name: Optional[str] = Form(DEFAULT_VLM_MODEL),
    api_key: Optional[str] = Form(None),
):
    """Answer follow-up questions about the currently inspected chart/map/image element."""
    try:
        if doc_id not in DOCUMENTS_CACHE:
            return JSONResponse(
                {"success": False, "error_type": "not_found", "error": "Không tìm thấy tài liệu."},
                status_code=404,
            )
        if page_num < 1 or page_num > len(DOCUMENTS_CACHE[doc_id]["pages"]):
            return JSONResponse(
                {"success": False, "error_type": "not_found", "error": f"Số trang {page_num} không hợp lệ."},
                status_code=404,
            )

        answer = answer_followup_question(
            doc_info=DOCUMENTS_CACHE[doc_id],
            page_num=page_num,
            point_title=point_title,
            question=question,
            model_name=model_name,
            api_key=api_key,
        )
        return JSONResponse({"success": True, "answer": answer})
    except Exception as exc:
        return _error_response(exc)
