"""Application configuration and environment loader."""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
APP_DIR = Path(__file__).resolve().parent
PROMPTS_DIR = APP_DIR / "core" / "prompts"
WEB_DIR = APP_DIR / "web"
TEMPLATES_DIR = WEB_DIR / "templates"
STATIC_DIR = WEB_DIR / "static"


def _load_dotenv_fallback(env_path: Path) -> None:
    """Load key=value pairs from .env without requiring external packages."""
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


try:
    from dotenv import load_dotenv

    load_dotenv(BASE_DIR / ".env")
except ImportError:
    _load_dotenv_fallback(BASE_DIR / ".env")


OPENROUTER_API_KEY: str = os.getenv("OPENROUTER_API_KEY", "").strip()
OPENROUTER_API_URL: str = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_VLM_MODEL: str = os.getenv("DEFAULT_VLM_MODEL", "google/gemini-3.5-flash-lite").strip()
APP_HOST: str = os.getenv("APP_HOST", "127.0.0.1").strip()
APP_PORT: int = int(os.getenv("APP_PORT", "8000"))
PDF_RENDER_DPI: int = int(os.getenv("PDF_RENDER_DPI", "150"))
MAX_LAYOUT_WORKERS: int = int(os.getenv("MAX_LAYOUT_WORKERS", "4"))
