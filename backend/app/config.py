"""Centralized environment-driven configuration."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_DIR.parent

# Load backend/.env if present (never overrides explicit env vars)
load_dotenv(BACKEND_DIR / ".env", override=False)


def _bool_env(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _float_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError:
        return default


@dataclass
class Settings:
    app_name: str = "KLH University Academic Rules Assistant"
    version: str = "1.0.0"

    # Storage paths (configurable via DATA_DIR for persistent disks in cloud hosting)
    data_dir: Path = field(default_factory=lambda: Path(os.getenv("DATA_DIR", str(BACKEND_DIR / "data"))))
    documents_dir: Path = field(
        default_factory=lambda: Path(os.getenv("DATA_DIR", str(BACKEND_DIR / "data"))) / "documents"
    )
    index_dir: Path = field(
        default_factory=lambda: Path(os.getenv("DATA_DIR", str(BACKEND_DIR / "data"))) / "index"
    )

    # LLM configuration
    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "auto").strip().lower())
    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", "").strip())
    gemini_model: str = field(default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip())
    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", "").strip())
    openai_model: str = field(default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip())
    groq_api_key: str = field(default_factory=lambda: os.getenv("GROQ_API_KEY", "").strip())
    groq_model: str = field(default_factory=lambda: os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip())
    mistral_api_key: str = field(default_factory=lambda: os.getenv("MISTRAL_API_KEY", "").strip())
    mistral_model: str = field(default_factory=lambda: os.getenv("MISTRAL_MODEL", "mistral-small-latest").strip())
    ollama_base_url: str = field(
        default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    )
    ollama_model: str = field(default_factory=lambda: os.getenv("OLLAMA_MODEL", "gemma4:latest").strip())
    llm_temperature: float = field(default_factory=lambda: _float_env("LLM_TEMPERATURE", 0.1))
    llm_max_tokens: int = field(default_factory=lambda: _int_env("LLM_MAX_TOKENS", 450))
    llm_timeout_seconds: int = field(default_factory=lambda: _int_env("LLM_TIMEOUT_SECONDS", 180))

    # Embedding & vector DB
    embedding_provider: str = field(default_factory=lambda: os.getenv("EMBEDDING_PROVIDER", "auto").strip().lower())
    embedding_model: str = field(default_factory=lambda: os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5").strip())
    embedding_allow_download: bool = field(default_factory=lambda: _bool_env("EMBEDDING_ALLOW_DOWNLOAD", True))
    vector_store_backend: str = field(default_factory=lambda: os.getenv("VECTOR_STORE_BACKEND", "auto").strip().lower())

    # PDF ingestion
    table_extractor: str = field(default_factory=lambda: os.getenv("TABLE_EXTRACTOR", "auto").strip().lower())
    chunk_size: int = field(default_factory=lambda: _int_env("CHUNK_SIZE", 900))
    chunk_overlap: int = field(default_factory=lambda: _int_env("CHUNK_OVERLAP", 180))
    max_upload_mb: int = field(default_factory=lambda: _int_env("MAX_UPLOAD_MB", 50))

    # Retrieval defaults
    top_k: int = field(default_factory=lambda: _int_env("TOP_K", 5))
    similarity_threshold: float = field(default_factory=lambda: _float_env("SIMILARITY_THRESHOLD", 0.22))
    hybrid_alpha: float = field(default_factory=lambda: _float_env("HYBRID_ALPHA", 0.65))
    rerank_enabled: bool = field(default_factory=lambda: _bool_env("RERANK_ENABLED", True))
    max_history_turns: int = field(default_factory=lambda: _int_env("MAX_HISTORY_TURNS", 6))

    # Security & networking
    admin_api_key: str = field(default_factory=lambda: os.getenv("ADMIN_API_KEY", "").strip())
    cors_origins: List[str] = field(
        default_factory=lambda: [
            origin.strip()
            for origin in os.getenv(
                "CORS_ORIGINS",
                "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://127.0.0.1:3000",
            ).split(",")
            if origin.strip()
        ]
    )
    # Optional regex for Netlify production & deploy preview HTTPS domains
    cors_origin_regex: str = field(
        default_factory=lambda: os.getenv(
            "CORS_ORIGIN_REGEX",
            r"^https://([a-z0-9-]+--)?[a-z0-9-]+\.netlify\.app$",
        ).strip()
    )

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.documents_dir.mkdir(parents=True, exist_ok=True)
        self.index_dir.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_dirs()

UNAVAILABLE_MESSAGE = (
    "Sorry, the requested information is not available in the provided academic regulations document."
)
