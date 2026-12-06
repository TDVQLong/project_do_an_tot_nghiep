"""Application configuration and environment loader.

Separates two model roles cleanly:
1. Primary system model (1B-3B VLM + optional LoRA adapter): PRIMARY_VLM_MODEL
2. Benchmark reference model (external large VLM for experiments only): BENCHMARK_GEMINI_MODEL
"""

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


def _safe_int_env(var_name: str, default: int) -> int:
    raw = os.getenv(var_name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


try:
    from dotenv import load_dotenv

    load_dotenv(BASE_DIR / ".env")
except ImportError:
    _load_dotenv_fallback(BASE_DIR / ".env")


# ---------------------------------------------------------------------------
# 1. Primary System VLM Configuration (1B-3B target model + optional LoRA)
# ---------------------------------------------------------------------------
PRIMARY_VLM_MODEL: str = (
    os.getenv("PRIMARY_VLM_MODEL", "").strip()
    or os.getenv("DEFAULT_VLM_MODEL", "").strip()
    or "Qwen/Qwen2.5-VL-3B-Instruct"
)
PRIMARY_VLM_LORA_ADAPTER: str = os.getenv("PRIMARY_VLM_LORA_ADAPTER", "").strip()
PRIMARY_VLM_API_URL: str = (
    os.getenv("PRIMARY_VLM_API_URL", "http://127.0.0.1:8001/v1/chat/completions").strip()
    or "http://127.0.0.1:8001/v1/chat/completions"
)
PRIMARY_VLM_API_KEY: str = os.getenv("PRIMARY_VLM_API_KEY", "").strip()

# Backward-compatible alias: the main app ALWAYS defaults to the primary 1B-3B model
DEFAULT_VLM_MODEL: str = PRIMARY_VLM_MODEL

# ---------------------------------------------------------------------------
# 2. Benchmark Reference Model Configuration (ONLY for experiments/)
# ---------------------------------------------------------------------------
BENCHMARK_GEMINI_MODEL: str = (
    os.getenv("BENCHMARK_GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
)
OPENROUTER_API_URL: str = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_API_KEY: str = os.getenv("OPENROUTER_API_KEY", "").strip()
BENCHMARK_API_URL: str = (
    os.getenv("BENCHMARK_API_URL", OPENROUTER_API_URL).strip() or OPENROUTER_API_URL
)
BENCHMARK_API_KEY: str = os.getenv("BENCHMARK_API_KEY", "").strip()

# ---------------------------------------------------------------------------
# 3. Local Server & Document Processing Settings
# ---------------------------------------------------------------------------
APP_HOST: str = os.getenv("APP_HOST", "127.0.0.1").strip() or "127.0.0.1"
APP_PORT: int = _safe_int_env("APP_PORT", 8000)
PDF_RENDER_DPI: int = _safe_int_env("PDF_RENDER_DPI", 150)
MAX_LAYOUT_WORKERS: int = _safe_int_env("MAX_LAYOUT_WORKERS", 4)
