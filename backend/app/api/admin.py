"""Dynamic multi-document management, re-indexing, status, and PDF page preview endpoints."""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, BackgroundTasks, Depends, File, Header, HTTPException, Query, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, Field

from app.dependencies import get_container
from app.models.schemas import IngestionStatus, PagePreviewResponse
from app.vectorstore.store import make_doc_id

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["Documents & Admin"])


def _verify_admin_key(x_admin_key: Optional[str] = Header(default=None)) -> None:
    c = get_container()
    expected = c.settings.admin_api_key
    if not expected:
        return
    if not x_admin_key or x_admin_key != expected:
        raise HTTPException(status_code=401, detail="Invalid or missing X-Admin-Key header.")


def _sanitize_pdf_filename(raw_name: str) -> str:
    name = Path(raw_name or "document.pdf").name
    name = re.sub(r"[^A-Za-z0-9._\- ]+", "_", name).strip()
    if not name.lower().endswith(".pdf"):
        name += ".pdf"
    return name or "document.pdf"


class RetrievalSettingsUpdate(BaseModel):
    top_k: Optional[int] = Field(default=None, ge=1, le=20)
    similarity_threshold: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    hybrid_alpha: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    rerank_enabled: Optional[bool] = None


@router.get("/admin/status", response_model=IngestionStatus)
@router.get("/documents/status", response_model=IngestionStatus)
def admin_status() -> IngestionStatus:
    return get_container().ingestion.get_status()


@router.get("/admin/documents")
@router.get("/documents")
def list_documents() -> dict:
    c = get_container()
    docs = [d.model_dump() for d in c.ingestion.list_documents()]
    return {
        "active_document": c.vector_store.manifest.get("active_document"),
        "documents_count": len(docs),
        "documents": docs,
    }


@router.post("/admin/upload", dependencies=[Depends(_verify_admin_key)])
@router.post("/documents/upload", dependencies=[Depends(_verify_admin_key)])
async def upload_and_index_pdf(
    file: UploadFile = File(...),
    replace_existing: bool = Query(default=False),
    replace_doc_id: Optional[str] = Query(default=None),
    background_tasks: BackgroundTasks = BackgroundTasks(),  # noqa: B008
    sync: bool = Query(default=True),
) -> dict:
    c = get_container()
    filename = _sanitize_pdf_filename(file.filename or "document.pdf")
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    max_bytes = c.settings.max_upload_mb * 1024 * 1024
    content = await file.read()
    if len(content) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(content) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds maximum allowed size of {c.settings.max_upload_mb} MB.",
        )
    if content[:5] != b"%PDF-":
        raise HTTPException(status_code=400, detail="File header does not match a valid PDF document.")

    # Optional replace mode: either replace all OR replace one specific document ID
    if replace_existing:
        for old_pdf in c.settings.documents_dir.glob("*.pdf"):
            if old_pdf.name != filename:
                old_pdf.unlink(missing_ok=True)
        c.vector_store.clear()
    elif replace_doc_id:
        c.ingestion.delete_document(replace_doc_id)

    dest_path = c.settings.documents_dir / filename
    dest_path.write_bytes(content)
    doc_id = make_doc_id(filename)

    if sync:
        try:
            status = c.ingestion.ingest_pdf(dest_path, doc_id=doc_id)
            return {
                "status": "indexed",
                "doc_id": doc_id,
                "filename": filename,
                "ingestion": status.model_dump(),
            }
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"PDF processing failed: {exc}") from exc

    background_tasks.add_task(c.ingestion.ingest_pdf, dest_path, doc_id)
    return {
        "status": "processing",
        "doc_id": doc_id,
        "filename": filename,
        "message": "Upload accepted. Automatic analysis & indexing started.",
    }


@router.post("/admin/reindex", dependencies=[Depends(_verify_admin_key)])
@router.post("/documents/{doc_id}/reindex", dependencies=[Depends(_verify_admin_key)])
def reindex_document(
    doc_id: Optional[str] = None,
    filename: Optional[str] = Query(default=None),
) -> dict:
    c = get_container()
    identifier = doc_id or filename
    if identifier:
        target = c.ingestion.get_pdf_path(identifier)
    else:
        target = c.ingestion.get_active_pdf_path()
    if not target or not target.exists():
        raise HTTPException(status_code=404, detail="No matching PDF document found to re-index.")
    try:
        resolved_id = c.vector_store.resolve_doc_id(target.name) or make_doc_id(target.name)
        status = c.ingestion.ingest_pdf(target, doc_id=resolved_id)
        return {
            "status": "reindexed",
            "doc_id": resolved_id,
            "filename": target.name,
            "ingestion": status.model_dump(),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Re-indexing failed: {exc}") from exc


@router.delete("/admin/documents/{filename}", dependencies=[Depends(_verify_admin_key)])
@router.delete("/documents/{doc_id}", dependencies=[Depends(_verify_admin_key)])
def delete_document(filename: Optional[str] = None, doc_id: Optional[str] = None) -> dict:
    c = get_container()
    identifier = doc_id or filename or ""
    removed_name = c.ingestion.delete_document(identifier)
    if not removed_name:
        raise HTTPException(status_code=404, detail="Document not found.")
    return {
        "status": "deleted",
        "filename": removed_name,
        "remaining_documents": len(c.vector_store.manifest.get("documents", {})),
    }


@router.patch("/admin/settings", dependencies=[Depends(_verify_admin_key)])
def update_retrieval_settings(payload: RetrievalSettingsUpdate) -> dict:
    c = get_container()
    if payload.top_k is not None:
        c.settings.top_k = payload.top_k
    if payload.similarity_threshold is not None:
        c.settings.similarity_threshold = payload.similarity_threshold
    if payload.hybrid_alpha is not None:
        c.settings.hybrid_alpha = payload.hybrid_alpha
    if payload.rerank_enabled is not None:
        c.settings.rerank_enabled = payload.rerank_enabled
    return {
        "status": "updated",
        "retrieval_defaults": {
            "top_k": c.settings.top_k,
            "similarity_threshold": c.settings.similarity_threshold,
            "hybrid_alpha": c.settings.hybrid_alpha,
            "rerank_enabled": c.settings.rerank_enabled,
        },
    }


@router.get("/document/page/{page_number}", response_model=PagePreviewResponse)
def get_document_page(page_number: int, doc: Optional[str] = Query(default=None)) -> PagePreviewResponse:
    c = get_container()
    try:
        return c.ingestion.get_page_preview(page_number, doc=doc)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/document/page/{page_number}/image")
def get_document_page_image(
    page_number: int,
    dpi: int = Query(default=135, ge=72, le=220),
    doc: Optional[str] = Query(default=None),
) -> Response:
    c = get_container()
    try:
        png = c.ingestion.render_page_png(page_number, dpi=dpi, doc=doc)
        return Response(content=png, media_type="image/png", headers={"Cache-Control": "no-cache"})
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
