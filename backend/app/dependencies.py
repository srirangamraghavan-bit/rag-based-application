"""Shared singleton application services container."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from app.config import Settings, settings
from app.ingestion.pipeline import IngestionManager
from app.llm.client import LLMClient
from app.rag.conversation import ConversationStore
from app.rag.pipeline import RAGPipeline
from app.vectorstore.embeddings import EmbeddingEngine
from app.vectorstore.store import HybridVectorStore

logger = logging.getLogger(__name__)


class ServiceContainer:
    def __init__(self, cfg: Settings) -> None:
        self.settings = cfg
        self.embedding_engine = EmbeddingEngine(
            provider=cfg.embedding_provider,
            model_name=cfg.embedding_model,
            allow_download=cfg.embedding_allow_download,
        )
        self.vector_store = HybridVectorStore(
            index_dir=cfg.index_dir,
            embedding_engine=self.embedding_engine,
            preferred_backend=cfg.vector_store_backend,
        )
        # Load existing index from disk if available
        loaded = self.vector_store.load()
        if not loaded:
            logger.info("No persisted index loaded on startup.")

        self.ingestion = IngestionManager(cfg, self.vector_store)
        self.llm_client = LLMClient(cfg)
        self.conversations = ConversationStore(max_turns=cfg.max_history_turns)
        self.rag = RAGPipeline(cfg, self.vector_store, self.llm_client, self.conversations)

        # Auto-index any PDF placed in data/documents if index is empty
        if not self.vector_store.is_ready:
            self._auto_discover_pdf()

        # Pre-warm already-configured Ollama model in background (non-blocking)
        self.llm_client.warmup_async()

    def _auto_discover_pdf(self) -> None:
        """Dynamically discover and index any PDF placed in backend/data/documents/ (no hardcoded filenames)."""
        for pdf_path in sorted(self.settings.documents_dir.glob("*.pdf")):
            if not pdf_path.is_file():
                continue
            try:
                if self.vector_store.resolve_doc_id(pdf_path.name):
                    continue
                logger.info("Auto-indexing discovered PDF: %s", pdf_path.name)
                self.ingestion.ingest_pdf(pdf_path)
            except Exception as exc:
                logger.warning("Auto-index failed for %s: %s", pdf_path.name, exc)


_container: Optional[ServiceContainer] = None


def get_container() -> ServiceContainer:
    global _container
    if _container is None:
        _container = ServiceContainer(settings)
    return _container
