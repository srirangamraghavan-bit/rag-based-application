"""Health monitoring and public configuration endpoints."""
from __future__ import annotations

from fastapi import APIRouter

from app.dependencies import get_container
from app.models.schemas import HealthResponse

router = APIRouter(prefix="/api", tags=["Health"])


@router.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    c = get_container()
    status = c.ingestion.get_status()
    docs = [d.model_dump() for d in c.ingestion.list_documents()]
    return HealthResponse(
        status="ok",
        app_name=c.settings.app_name,
        version=c.settings.version,
        knowledge_base_ready=c.vector_store.is_ready,
        active_document=status.active_document,
        documents_count=len(docs),
        documents=docs,
        total_chunks=status.total_chunks,
        total_pages=status.total_pages,
        total_tables=status.tables_extracted,
        llm=c.llm_client.info(),
        embeddings=c.embedding_engine.info(),
        vector_store=c.vector_store.info(),
        retrieval_defaults={
            "top_k": c.settings.top_k,
            "similarity_threshold": c.settings.similarity_threshold,
            "hybrid_alpha": c.settings.hybrid_alpha,
            "rerank_enabled": c.settings.rerank_enabled,
        },
    )


@router.get("/suggestions")
def get_suggested_questions() -> dict:
    return {
        "welcome_message": (
            "Welcome to the Academic Rules Assistant. Ask any question about university "
            "academic regulations, and I'll help you find the relevant information from "
            "the official document."
        ),
        "suggestions": [
            "What are the attendance requirements?",
            "What are the examination eligibility criteria?",
            "How does the grading system work?",
            "What are the promotion requirements?",
            "What happens if my attendance is below the minimum requirement?",
            "How are internal and external marks evaluated?",
        ],
    }
