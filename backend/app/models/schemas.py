"""Pydantic schemas for API requests, responses, and document metadata."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, computed_field


class DocumentChunk(BaseModel):
    chunk_id: str
    doc_id: str = ""
    doc_name: str
    page_number: int = Field(..., ge=1)
    section_number: str = "General"
    section_title: str = "Academic Regulations"
    subsection: str = ""
    content_type: Literal["paragraph", "table", "heading_section"] = "paragraph"
    text: str
    raw_markdown: Optional[str] = None
    char_count: int = 0
    table_index: Optional[int] = None

    @computed_field
    @property
    def document_name(self) -> str:
        return self.doc_name

    @computed_field
    @property
    def section_name(self) -> str:
        return self.section_title

    @computed_field
    @property
    def content(self) -> str:
        return self.raw_markdown if (self.content_type == "table" and self.raw_markdown) else self.text


class Citation(BaseModel):
    chunk_id: str
    doc_id: str = ""
    doc_name: str
    page_number: int
    section_number: str
    section_title: str
    subsection: str = ""
    content_type: str = "paragraph"
    score: float
    semantic_score: float = 0.0
    lexical_score: float = 0.0
    snippet: str
    raw_markdown: Optional[str] = None


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str
    answer: Optional[str] = None
    source: Optional[str] = None
    source_document: Optional[str] = None
    source_documents: List[str] = Field(default_factory=list)
    pdf_page: Optional[str] = None
    search_mode: Optional[str] = None
    selected_document: Optional[str] = None
    citations: List[Citation] = Field(default_factory=list)
    rewritten_query: Optional[str] = None
    confidence: Optional[float] = None
    is_grounded: bool = True
    is_unavailable: bool = False
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"))


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1500)
    session_id: Optional[str] = None
    search_mode: Literal["all", "selected"] = "all"
    selected_document: Optional[str] = None
    document_ids: Optional[List[str]] = None
    top_k: Optional[int] = Field(default=None, ge=1, le=20)
    similarity_threshold: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    rerank_enabled: Optional[bool] = None


class ChatResponse(BaseModel):
    session_id: str
    question: str
    rewritten_query: str
    formatted_response: str
    answer: str
    source: str
    source_document: str = ""
    source_documents: List[str] = Field(default_factory=list)
    section: str = ""
    pdf_page: str
    search_mode: str = "all"
    selected_document: Optional[str] = None
    citations: List[Citation] = Field(default_factory=list)
    confidence: float = 0.0
    is_grounded: bool = True
    is_unavailable: bool = False
    llm_provider: str = ""
    llm_model: str = ""
    embedding_backend: str = ""
    vector_backend: str = ""
    retrieval_count: int = 0
    latency_ms: int = 0
    warnings: List[str] = Field(default_factory=list)


class PipelineStageStatus(BaseModel):
    stage: str
    status: Literal["idle", "running", "completed", "failed"] = "idle"
    message: str = ""
    progress: int = Field(default=0, ge=0, le=100)


class DocumentInfo(BaseModel):
    doc_id: str = ""
    filename: str
    size_bytes: int
    pages: int = 0
    paragraphs_extracted: int = 0
    tables_extracted: int = 0
    chunks_count: int = 0
    sections_count: int = 0
    status: str = "uploaded"
    uploaded_at: Optional[str] = None
    indexed_at: Optional[str] = None
    is_active: bool = False
    file_hash: Optional[str] = None
    error: Optional[str] = None


class IngestionStatus(BaseModel):
    state: Literal["empty", "processing", "ready", "error"] = "empty"
    indexing_status: str = "idle"
    vector_store_ready: bool = False
    message: str = "No PDF documents indexed yet."
    active_document: Optional[str] = None
    documents_count: int = 0
    total_pages: int = 0
    total_chunks: int = 0
    paragraph_chunks: int = 0
    table_chunks: int = 0
    tables_extracted: int = 0
    unique_sections: int = 0
    embedding_backend: str = "uninitialized"
    embedding_model: str = ""
    vector_backend: str = "uninitialized"
    table_extractor: str = ""
    last_indexed_at: Optional[str] = None
    error: Optional[str] = None
    stages: List[PipelineStageStatus] = Field(default_factory=list)


class PagePreviewResponse(BaseModel):
    doc_name: str
    page_number: int
    total_pages: int
    text: str
    tables: List[Dict[str, Any]] = Field(default_factory=list)
    sections_on_page: List[str] = Field(default_factory=list)
    has_image: bool = True


class HealthResponse(BaseModel):
    status: str
    app_name: str
    version: str
    knowledge_base_ready: bool
    active_document: Optional[str] = None
    documents_count: int = 0
    documents: List[Dict[str, Any]] = Field(default_factory=list)
    total_chunks: int = 0
    total_pages: int = 0
    total_tables: int = 0
    llm: Dict[str, Any]
    embeddings: Dict[str, Any]
    vector_store: Dict[str, Any]
    retrieval_defaults: Dict[str, Any]
