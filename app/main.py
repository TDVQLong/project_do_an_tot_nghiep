"""FastAPI entry point for the Interactive Document AI system."""

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import router as api_router
from app.config import APP_HOST, APP_PORT, STATIC_DIR, TEMPLATES_DIR

app = FastAPI(
    title="Interactive Document AI — Trích xuất Biểu đồ & Hình ảnh trong Văn bản",
    version="1.0.0",
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.include_router(api_router)


@app.get("/", response_class=HTMLResponse)
async def serve_index():
    """Serve the interactive Split-Screen Document Viewer."""
    html_path = TEMPLATES_DIR / "index.html"
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    import uvicorn

    print(f"\n[+] Khởi động Interactive Document AI tại: http://{APP_HOST}:{APP_PORT}")
    uvicorn.run("app.main:app", host=APP_HOST, port=APP_PORT, reload=False)
