"""Dynamic multi-document PDF ingestion pipeline with live stage tracking & persistence."""
from __future__ import annotations

import hashlib
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

import pymupdf as fitz

from app.config import Settings
from app.ingestion.chunker import build_chunks
from app.ingestion.table_extractor import extract_tables
from app.ingestion.text_extractor import extract_text_and_assign_sections
from app.models.schemas import DocumentInfo, IngestionStatus, PagePreviewResponse, PipelineStageStatus
from app.vectorstore.store import HybridVectorStore, make_doc_id

logger = logging.getLogger(__name__)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()[:16]


class IngestionManager:
    """Thread-safe multi-document PDF ingestion, deletion, re-indexing & preview manager."""

    def __init__(self, settings: Settings, vector_store: HybridVectorStore) -> None:
        self.settings = settings
        self.vector_store = vector_store
        self._lock = threading.Lock()
        self._status = self._initial_status()

    def _default_stages(self) -> List[PipelineStageStatus]:
        return [
            PipelineStageStatus(stage="Uploading document", status="idle", message="Waiting for PDF", progress=0),
            PipelineStageStatus(stage="Extracting content", status="idle", message="Pending", progress=0),
            PipelineStageStatus(stage="Extracting tables", status="idle", message="Pending", progress=0),
            PipelineStageStatus(stage="Generating embeddings", status="idle", message="Pending", progress=0),
            PipelineStageStatus(stage="Building vector index", status="idle", message="Pending", progress=0),
            PipelineStageStatus(stage="Completed successfully", status="idle", message="Pending", progress=0),
        ]

    def _initial_status(self) -> IngestionStatus:
        if self.vector_store.is_ready:
            m = self.vector_store.manifest
            docs_count = len(m.get("documents", {}))
            stages = self._default_stages()
            for s in stages:
                s.status = "completed"
                s.progress = 100
                s.message = "Loaded from persisted index"
            return IngestionStatus(
                state="ready",
                indexing_status="completed",
                vector_store_ready=True,
                message=f"Knowledge base ready ({docs_count} document(s), {m.get('total_chunks', len(self.vector_store.chunks))} chunks indexed).",
                active_document=m.get("active_document"),
                documents_count=docs_count,
                total_pages=int(m.get("total_pages", 0)),
                total_chunks=int(m.get("total_chunks", len(self.vector_store.chunks))),
                paragraph_chunks=int(m.get("paragraph_chunks", 0)),
                table_chunks=int(m.get("table_chunks", 0)),
                tables_extracted=int(m.get("tables_extracted", 0)),
                unique_sections=int(m.get("unique_sections", 0)),
                embedding_backend=str(m.get("embedding_backend", self.vector_store.embedding_engine.backend_name)),
                embedding_model=str(m.get("embedding_model", self.vector_store.embedding_engine.model_name)),
                vector_backend=str(m.get("vector_backend", self.vector_store.backend_name)),
                table_extractor=str(m.get("table_extractor", self.settings.table_extractor)),
                last_indexed_at=m.get("last_indexed_at"),
                stages=stages,
            )
        return IngestionStatus(
            state="empty",
            indexing_status="idle",
            vector_store_ready=False,
            message="No PDF documents indexed yet. Upload a PDF through the Admin Dashboard.",
            documents_count=0,
            embedding_backend=self.vector_store.embedding_engine.backend_name,
            embedding_model=self.vector_store.embedding_engine.model_name,
            vector_backend=self.vector_store.backend_name,
            table_extractor=self.settings.table_extractor,
            stages=self._default_stages(),
        )

    def refresh_status_from_store(self) -> IngestionStatus:
        with self._lock:
            self._status = self._initial_status()
            return self._status.model_copy(deep=True)

    def _update_stage(self, idx: int, status: str, message: str, progress: int) -> None:
        with self._lock:
            self._status.stages[idx].status = status  # type: ignore[assignment]
            self._status.stages[idx].message = message
            self._status.stages[idx].progress = progress

    def get_status(self) -> IngestionStatus:
        with self._lock:
            return self._status.model_copy(deep=True)

    def ingest_pdf(self, pdf_path: Path, doc_id: Optional[str] = None, make_active: bool = True) -> IngestionStatus:
        """Extract, OCR embedded images, chunk, embed, and UPSERT one PDF without erasing other indexed PDFs."""
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        target_doc_id = doc_id or make_doc_id(pdf_path.name)

        with self._lock:
            self._status = IngestionStatus(
                state="processing",
                indexing_status="processing",
                vector_store_ready=self.vector_store.is_ready,
                message=f"Processing {pdf_path.name}...",
                active_document=pdf_path.name,
                documents_count=len(self.vector_store.manifest.get("documents", {})),
                embedding_backend=self.vector_store.embedding_engine.backend_name,
                embedding_model=self.vector_store.embedding_engine.model_name,
                vector_backend=self.vector_store.backend_name,
                stages=self._default_stages(),
            )

        try:
            # Stage 0: Validation
            self._update_stage(0, "running", f"Validating {pdf_path.name}...", 40)
            with pdf_path.open("rb") as f:
                header = f.read(5)
            if header != b"%PDF-":
                raise ValueError("Uploaded file is not a valid PDF document.")
            file_hash = _sha256_file(pdf_path)
            with fitz.open(str(pdf_path)) as doc:
                if len(doc) == 0:
                    raise ValueError("The uploaded PDF contains zero pages.")
                page_count = len(doc)
            self._update_stage(0, "completed", f"Validated {pdf_path.name} ({page_count} pages)", 100)

            # Stage 2: Extract vector tables + OCR embedded image tables
            self._update_stage(2, "running", "Extracting vector tables & OCR on embedded images...", 35)
            tables, used_extractor = extract_tables(pdf_path, extractor=self.settings.table_extractor)
            self._update_stage(
                2,
                "completed",
                f"Extracted {len(tables)} tables ({used_extractor})",
                100,
            )

            # Stage 1: Extract text, headings, sections & build structure-aware chunks
            self._update_stage(1, "running", "Extracting text, headings, sections & page numbers...", 45)
            pages, total_pages = extract_text_and_assign_sections(pdf_path, tables=tables)
            chunks = build_chunks(
                doc_name=pdf_path.name,
                pages=pages,
                tables=tables,
                chunk_size=self.settings.chunk_size,
                chunk_overlap=self.settings.chunk_overlap,
                doc_id=target_doc_id,
            )
            if not chunks:
                raise ValueError(
                    "No readable text or tables could be extracted from this PDF."
                )
            para_count = sum(1 for c in chunks if c.content_type == "paragraph")
            table_chunk_count = sum(1 for c in chunks if c.content_type == "table")
            sections = {f"{c.section_number}:{c.section_title}" for c in chunks if c.section_title}
            self._update_stage(
                1,
                "completed",
                f"{total_pages} pages → {len(chunks)} chunks ({para_count} text, {table_chunk_count} table)",
                100,
            )

            # Stage 3 & 4: Generate embeddings & upsert into persistent vector database
            self._update_stage(
                3,
                "running",
                f"Embedding {len(chunks)} chunks via {self.vector_store.embedding_engine.model_name}...",
                50,
            )
            self._update_stage(4, "running", f"Upserting into {self.vector_store.backend_name} index...", 50)

            now_iso = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
            existing_meta = self.vector_store.manifest.get("documents", {}).get(target_doc_id, {})
            doc_meta = {
                "doc_id": target_doc_id,
                "filename": pdf_path.name,
                "file_hash": file_hash,
                "size_bytes": pdf_path.stat().st_size,
                "total_pages": total_pages,
                "total_chunks": len(chunks),
                "paragraph_chunks": para_count,
                "table_chunks": table_chunk_count,
                "tables_extracted": len(tables),
                "unique_sections": len(sections),
                "table_extractor": used_extractor,
                "chunk_size": self.settings.chunk_size,
                "chunk_overlap": self.settings.chunk_overlap,
                "uploaded_at": existing_meta.get("uploaded_at") or now_iso,
                "last_indexed_at": now_iso,
                "status": "indexed",
            }
            self.vector_store.upsert_document(target_doc_id, chunks, doc_meta)
            if not self.vector_store.is_ready:
                raise RuntimeError("Vector store failed to become ready after indexing.")

            self._update_stage(
                3,
                "completed",
                f"Embedded {len(chunks)} chunks (dim={self.vector_store.embedding_engine.dimension})",
                100,
            )
            self._update_stage(
                4,
                "completed",
                f"Persisted {len(self.vector_store.chunks)} total vectors across {len(self.vector_store.manifest.get('documents', {}))} document(s)",
                100,
            )
            self._update_stage(
                5,
                "completed",
                f"Indexed {pdf_path.name} ({total_pages} pages, {len(chunks)} chunks)",
                100,
            )

            m = self.vector_store.manifest
            with self._lock:
                self._status = IngestionStatus(
                    state="ready",
                    indexing_status="completed",
                    vector_store_ready=True,
                    message=f"Indexed {pdf_path.name} ({total_pages} pages, {len(chunks)} chunks, {len(tables)} tables). Total KB: {m.get('documents_count', 1)} document(s).",
                    active_document=pdf_path.name if make_active else m.get("active_document"),
                    documents_count=int(m.get("documents_count", 1)),
                    total_pages=int(m.get("total_pages", total_pages)),
                    total_chunks=int(m.get("total_chunks", len(chunks))),
                    paragraph_chunks=int(m.get("paragraph_chunks", para_count)),
                    table_chunks=int(m.get("table_chunks", table_chunk_count)),
                    tables_extracted=int(m.get("tables_extracted", len(tables))),
                    unique_sections=int(m.get("unique_sections", len(sections))),
                    embedding_backend=self.vector_store.embedding_engine.backend_name,
                    embedding_model=self.vector_store.embedding_engine.model_name,
                    vector_backend=self.vector_store.backend_name,
                    table_extractor=used_extractor,
                    last_indexed_at=now_iso,
                    stages=self._status.stages,
                )
            logger.info(
                "Ingestion complete: %s [doc_id=%s] (%d pages, %d chunks, %d tables)",
                pdf_path.name,
                target_doc_id,
                total_pages,
                len(chunks),
                len(tables),
            )
            return self.get_status()

        except Exception as exc:
            logger.exception("Ingestion failed for %s", pdf_path.name)
            with self._lock:
                for st in self._status.stages:
                    if st.status == "running":
                        st.status = "failed"
                        st.message = str(exc)
                self._status.state = "error" if not self.vector_store.is_ready else "ready"
                self._status.indexing_status = "failed"
                self._status.vector_store_ready = self.vector_store.is_ready
                self._status.error = str(exc)
                self._status.message = f"Failed to process {pdf_path.name}: {exc}"
            raise

    def delete_document(self, identifier: str) -> Optional[str]:
        """Delete PDF file AND remove only its vectors/chunks from the index."""
        did = self.vector_store.resolve_doc_id(identifier)
        target_name = None
        if did:
            meta = self.vector_store.manifest.get("documents", {}).get(did, {})
            target_name = meta.get("filename")
        if not target_name:
            cand = self.settings.documents_dir / Path(identifier).name
            if cand.exists():
                target_name = cand.name
                did = did or make_doc_id(target_name)
        if not target_name:
            return None

        pdf_path = self.settings.documents_dir / Path(target_name).name
        pdf_path.unlink(missing_ok=True)
        if did:
            self.vector_store.remove_document(did)
        self.refresh_status_from_store()
        logger.info("Deleted document %s [doc_id=%s]", target_name, did)
        return target_name

    def list_documents(self) -> List[DocumentInfo]:
        docs: List[DocumentInfo] = []
        indexed_map = self.vector_store.manifest.get("documents", {})
        active_name = self.vector_store.manifest.get("active_document")
        seen_names: set[str] = set()

        for pdf_file in sorted(self.settings.documents_dir.glob("*.pdf")):
            seen_names.add(pdf_file.name)
            did = self.vector_store.resolve_doc_id(pdf_file.name) or make_doc_id(pdf_file.name)
            meta = indexed_map.get(did)
            pages = int(meta.get("total_pages", 0)) if meta else 0
            if pages == 0:
                try:
                    with fitz.open(str(pdf_file)) as d:
                        pages = len(d)
                except Exception:
                    pass
            stat = pdf_file.stat()
            uploaded_iso = (
                (meta or {}).get("uploaded_at")
                or datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat().replace("+00:00", "Z")
            )
            docs.append(
                DocumentInfo(
                    doc_id=did,
                    filename=pdf_file.name,
                    size_bytes=stat.st_size,
                    pages=pages,
                    paragraphs_extracted=int((meta or {}).get("paragraph_chunks", 0)),
                    tables_extracted=int((meta or {}).get("tables_extracted", 0)),
                    chunks_count=int((meta or {}).get("total_chunks", 0)),
                    sections_count=int((meta or {}).get("unique_sections", 0)),
                    status="indexed" if meta else "pending",
                    uploaded_at=uploaded_iso,
                    indexed_at=(meta or {}).get("last_indexed_at"),
                    is_active=bool(meta) and (pdf_file.name == active_name or len(indexed_map) >= 1),
                    file_hash=(meta or {}).get("file_hash"),
                )
            )
        docs.sort(key=lambda d: d.indexed_at or d.uploaded_at or "", reverse=True)
        return docs

    def get_pdf_path(self, identifier: Optional[str] = None) -> Optional[Path]:
        if identifier:
            did = self.vector_store.resolve_doc_id(identifier)
            if did:
                fname = self.vector_store.manifest.get("documents", {}).get(did, {}).get("filename")
                if fname:
                    cand = self.settings.documents_dir / Path(fname).name
                    if cand.exists():
                        return cand
            cand = self.settings.documents_dir / Path(identifier).name
            if cand.exists():
                return cand
            return None
        return self.get_active_pdf_path()

    def get_active_pdf_path(self) -> Optional[Path]:
        active = self.vector_store.manifest.get("active_document")
        if active:
            candidate = self.settings.documents_dir / Path(active).name
            if candidate.exists():
                return candidate
        pdfs = sorted(self.settings.documents_dir.glob("*.pdf"))
        return pdfs[0] if pdfs else None

    def get_page_preview(self, page_number: int, doc: Optional[str] = None) -> PagePreviewResponse:
        pdf_path = self.get_pdf_path(doc)
        if not pdf_path:
            raise FileNotFoundError(f"Requested PDF document not found: {doc or '(none loaded)'}")
        with fitz.open(str(pdf_path)) as pdf_doc:
            total = len(pdf_doc)
            if page_number < 1 or page_number > total:
                raise ValueError(f"Page number must be between 1 and {total}.")
            page = pdf_doc[page_number - 1]
            text = page.get_text("text").strip()

        did = self.vector_store.resolve_doc_id(pdf_path.name) or make_doc_id(pdf_path.name)
        page_chunks = [
            c for c in self.vector_store.chunks if (c.doc_id == did or c.doc_name == pdf_path.name) and c.page_number == page_number
        ]
        tables = [
            {
                "table_index": c.table_index,
                "section": f"{c.section_number}: {c.section_title}" if c.section_number != "General" else c.section_title,
                "markdown": c.raw_markdown or "",
            }
            for c in page_chunks
            if c.content_type == "table" and c.raw_markdown
        ]
        sections = list(
            dict.fromkeys(
                f"{c.section_number}: {c.section_title}" if c.section_number != "General" else c.section_title
                for c in page_chunks
                if c.section_title
            )
        )
        return PagePreviewResponse(
            doc_name=pdf_path.name,
            page_number=page_number,
            total_pages=total,
            text=text,
            tables=tables,
            sections_on_page=sections,
            has_image=True,
        )

    def render_page_png(self, page_number: int, dpi: int = 135, doc: Optional[str] = None) -> bytes:
        pdf_path = self.get_pdf_path(doc)
        if not pdf_path:
            raise FileNotFoundError(f"Requested PDF document not found: {doc or '(none loaded)'}")
        with fitz.open(str(pdf_path)) as pdf_doc:
            if page_number < 1 or page_number > len(pdf_doc):
                raise ValueError(f"Page number must be between 1 and {len(pdf_doc)}.")
            page = pdf_doc[page_number - 1]
            pix = page.get_pixmap(dpi=dpi, alpha=False)
            return pix.tobytes("png")
