"""Student chat, conversational memory, and source citation endpoints."""
from __future__ import annotations

import json
import logging

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from app.dependencies import get_container
from app.models.schemas import ChatRequest, ChatResponse

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["Chat"])


@router.post("/chat/stream")
def chat_stream_endpoint(payload: ChatRequest) -> StreamingResponse:
    """Server-Sent Events streaming endpoint: emits citations immediately, then tokens live from Ollama."""
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    c = get_container()

    def _event_gen():
        try:
            for event in c.rag.answer_question_stream(
                question=question,
                session_id=payload.session_id,
                search_mode=payload.search_mode,
                selected_document=payload.selected_document,
                document_ids=payload.document_ids,
                top_k=payload.top_k,
                similarity_threshold=payload.similarity_threshold,
                rerank_enabled=payload.rerank_enabled,
            ):
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        except Exception as exc:
            logger.exception("Error in /api/chat/stream")
            yield f"data: {json.dumps({'type': 'error', 'detail': str(exc)})}\n\n"

    return StreamingResponse(
        _event_gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/chat", response_model=ChatResponse)
def chat_endpoint(payload: ChatRequest) -> ChatResponse:
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    c = get_container()
    try:
        return c.rag.answer_question(
            question=question,
            session_id=payload.session_id,
            search_mode=payload.search_mode,
            selected_document=payload.selected_document,
            document_ids=payload.document_ids,
            top_k=payload.top_k,
            similarity_threshold=payload.similarity_threshold,
            rerank_enabled=payload.rerank_enabled,
        )
    except RuntimeError as exc:
        logger.error("RAG runtime error: %s", exc)
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Unexpected error in /api/chat")
        raise HTTPException(status_code=500, detail=f"Internal server error: {exc}") from exc


@router.get("/sessions")
def list_sessions() -> dict:
    c = get_container()
    return {"sessions": c.conversations.list_sessions()}


@router.get("/sessions/{session_id}")
def get_session_messages(session_id: str) -> dict:
    c = get_container()
    messages = c.conversations.get_history(session_id)
    return {
        "session_id": session_id,
        "messages": [m.model_dump() for m in messages],
    }


@router.post("/sessions/{session_id}/clear")
def clear_session(session_id: str) -> dict:
    c = get_container()
    c.conversations.clear_session(session_id)
    return {"status": "cleared", "session_id": session_id}


@router.delete("/sessions/{session_id}")
def delete_session(session_id: str) -> dict:
    c = get_container()
    removed = c.conversations.delete_session(session_id)
    if not removed:
        raise HTTPException(status_code=404, detail="Session not found.")
    return {"status": "deleted", "session_id": session_id}
