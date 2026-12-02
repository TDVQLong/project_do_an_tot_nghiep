"""REST API endpoints for document ingestion, layout analysis, and point/box inspection."""

import uuid
from typing import Any, Dict, Optional

from fastapi import APIRouter, File, Form, HTTPException, Response, UploadFile
from fastapi.responses import JSONResponse

from app.config import DEFAULT_VLM_MODEL
from app.core.layout_analyzer import analyze_document_pages
from app.core.pdf_processor import extract_pages_from_bytes
from app.core.visual_grounding import answer_followup_question, inspect_visual_region

router = APIRouter(prefix="/api", tags=["document-ai"])

# In-memory cache for active document sessions (Layer 5 prototype)
DOCUMENTS_CACHE: Dict[str, Dict[str, Any]] = {}


@router.post("/upload-document")
async def upload_document(
    file: UploadFile = File(...),
    model_name: Optional[str] = Form(DEFAULT_VLM_MODEL),
    api_key: Optional[str] = Form(None),
):
    """Ingest PDF/image, render pages, extract text, and run VLM layout detection."""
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

        cached_pages = []
        response_pages = []
        total_elements = 0

        for p in pages_data:
            p_num = p["page_num"]
            elems = detection_results.get(p_num, [])
            total_elements += len(elems)

            cached_pages.append(
                {
                    "page_num": p_num,
                    "width": p["width"],
                    "height": p["height"],
                    "text": p["text"],
                    "img_bytes": p["img_bytes"],
                    "elements": elems,
                }
            )
            response_pages.append(
                {
                    "page_num": p_num,
                    "width": p["width"],
                    "height": p["height"],
                    "text_preview": p["text"][:300] + ("..." if len(p["text"]) > 300 else ""),
                    "elements_count": len(elems),
                    "elements": elems,
                }
            )

        DOCUMENTS_CACHE[doc_id] = {
            "doc_id": doc_id,
            "filename": filename,
            "total_pages": len(pages_data),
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
                "pages": response_pages,
            }
        )
    except Exception as exc:
        return JSONResponse({"success": False, "error": str(exc)}, status_code=500)


@router.get("/document/{doc_id}/page/{page_num}/image")
async def get_page_image(doc_id: str, page_num: int):
    """Serve rendered PNG image of a specific document page."""
    if doc_id not in DOCUMENTS_CACHE:
        raise HTTPException(status_code=404, detail="Không tìm thấy tài liệu")
    doc_info = DOCUMENTS_CACHE[doc_id]
    if page_num < 1 or page_num > len(doc_info["pages"]):
        raise HTTPException(status_code=404, detail="Không tìm thấy trang")
    return Response(content=doc_info["pages"][page_num - 1]["img_bytes"], media_type="image/png")


@router.post("/inspect-point")
async def inspect_point(
    doc_id: str = Form(...),
    page_num: int = Form(...),
    click_x: float = Form(...),
    click_y: float = Form(...),
    element_id: Optional[str] = Form(None),
    element_title: Optional[str] = Form(None),
    model_name: Optional[str] = Form(DEFAULT_VLM_MODEL),
    api_key: Optional[str] = Form(None),
):
    """Run Layer 3 & 4 extraction and context linking for a clicked box or point."""
    try:
        if doc_id not in DOCUMENTS_CACHE:
            return JSONResponse({"success": False, "error": "Tài liệu không tồn tại"}, status_code=404)

        doc_info = DOCUMENTS_CACHE[doc_id]
        if page_num < 1 or page_num > len(doc_info["pages"]):
            return JSONResponse({"success": False, "error": "Số trang không hợp lệ"}, status_code=404)

        patch_b64, matched_element, parsed_result = inspect_visual_region(
            doc_info=doc_info,
            page_num=page_num,
            click_x=click_x,
            click_y=click_y,
            element_id=element_id,
            element_title=element_title,
            model_name=model_name,
            api_key=api_key,
        )

        return JSONResponse(
            {
                "success": True,
                "page_num": page_num,
                "click_coords": {"x": round(click_x, 1), "y": round(click_y, 1)},
                "patch_b64": f"data:image/png;base64,{patch_b64}",
                "element": matched_element,
                "result": parsed_result,
            }
        )
    except Exception as exc:
        return JSONResponse({"success": False, "error": str(exc)}, status_code=500)


@router.post("/ask-point")
async def ask_point(
    doc_id: str = Form(...),
    page_num: int = Form(...),
    point_title: str = Form(...),
    question: str = Form(...),
    model_name: Optional[str] = Form(DEFAULT_VLM_MODEL),
    api_key: Optional[str] = Form(None),
):
    """Answer follow-up questions about the currently inspected chart/diagram element."""
    try:
        if doc_id not in DOCUMENTS_CACHE:
            return JSONResponse({"success": False, "error": "Không tìm thấy tài liệu"}, status_code=404)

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
        return JSONResponse({"success": False, "error": str(exc)}, status_code=500)
