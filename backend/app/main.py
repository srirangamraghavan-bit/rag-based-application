"""FastAPI application entrypoint for KLH University Academic Rules Assistant."""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from logging.handlers import RotatingFileHandler

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import admin, chat, health
from app.config import settings
from app.dependencies import get_container

_LOGS_DIR = settings.data_dir / "logs"
_LOGS_DIR.mkdir(parents=True, exist_ok=True)
_LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"

logging.basicConfig(
    level=logging.INFO,
    format=_LOG_FORMAT,
    handlers=[
        logging.StreamHandler(),
        RotatingFileHandler(_LOGS_DIR / "app.log", maxBytes=5_000_000, backupCount=3, encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting %s v%s...", settings.app_name, settings.version)
    container = get_container()
    logger.info("LLM status: %s", container.llm_client.info())
    logger.info("Embedding status: %s", container.embedding_engine.info())
    logger.info("Vector store status: %s", container.vector_store.info())
    yield
    logger.info("Shutting down %s.", settings.app_name)


app = FastAPI(
    title=settings.app_name,
    description=(
        "Production-quality Retrieval-Augmented Generation (RAG) API for querying "
        "official KLH University academic regulations strictly from KLH Document.pdf."
    ),
    version=settings.version,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_origin_regex=settings.cors_origin_regex or None,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router)
app.include_router(chat.router)
app.include_router(admin.router)


@app.get("/")
def root() -> dict:
    return {
        "app": settings.app_name,
        "version": settings.version,
        "docs": "/docs",
        "health": "/api/health",
    }
