"""Persistent hybrid vector store (FAISS / ChromaDB / exact NumPy cosine + BM25 lexical index)."""
from __future__ import annotations

import json
import logging
import math
import pickle
import re
import threading
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from app.models.schemas import DocumentChunk
from app.vectorstore.embeddings import EmbeddingEngine

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.%-][a-z0-9]+)*")
_STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "to", "of", "in", "on", "for", "with", "at", "by", "from", "as", "or", "and",
    "it", "its", "this", "that", "these", "those", "i", "me", "my", "we", "you",
    "your", "can", "could", "should", "would", "will", "shall", "do", "does", "did",
    "what", "when", "where", "which", "who", "whom", "how", "why", "if", "then",
    "there", "their", "they", "them", "about", "into", "over", "under", "am",
    "have", "has", "had", "any", "some", "tell", "give", "please", "explain",
}


def tokenize(text: str) -> List[str]:
    tokens = _TOKEN_RE.findall(text.lower())
    return [t for t in tokens if t not in _STOP_WORDS and len(t) > 1 or t.isdigit()]


@dataclass
class SearchHit:
    chunk: DocumentChunk
    combined_score: float
    semantic_score: float
    lexical_score: float


class BM25Index:
    """Lightweight dependency-free Okapi BM25 index for exact term & regulation number matching."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.doc_freqs: List[Counter[str]] = []
        self.doc_lens: List[int] = []
        self.avg_len: float = 0.0
        self.idf: Dict[str, float] = {}
        self.n_docs: int = 0

    def fit(self, texts: List[str]) -> None:
        self.doc_freqs = []
        self.doc_lens = []
        df_counts: Counter[str] = Counter()

        for text in texts:
            toks = tokenize(text)
            tf = Counter(toks)
            self.doc_freqs.append(tf)
            self.doc_lens.append(len(toks))
            for term in tf:
                df_counts[term] += 1

        self.n_docs = len(texts)
        self.avg_len = (sum(self.doc_lens) / self.n_docs) if self.n_docs else 0.0
        self.idf = {
            term: math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))
            for term, df in df_counts.items()
        }

    def scores(self, query: str) -> np.ndarray:
        if self.n_docs == 0:
            return np.zeros(0, dtype=np.float32)
        q_toks = list(dict.fromkeys(tokenize(query)))
        out = np.zeros(self.n_docs, dtype=np.float32)
        if not q_toks:
            return out

        # Precompute denominator constants & skip docs missing all query terms
        valid_terms = [(t, self.idf.get(t, 0.0)) for t in q_toks if t in self.idf]
        if not valid_terms:
            return out
        k1 = self.k1
        k1_plus_1 = k1 + 1.0
        b = self.b
        avg_len = max(self.avg_len, 1e-6)

        for i in range(self.n_docs):
            tf = self.doc_freqs[i]
            matched_score = 0.0
            denom_base = None
            for term, idf in valid_terms:
                f = tf.get(term, 0)
                if f > 0:
                    if denom_base is None:
                        denom_base = k1 * (1.0 - b + b * (self.doc_lens[i] / avg_len))
                    matched_score += idf * (f * k1_plus_1) / (f + denom_base)
            if matched_score > 0.0:
                out[i] = matched_score
        return out


def make_doc_id(filename: str) -> str:
    """Create a stable, URL-safe unique document identifier from filename."""
    stem = re.sub(r"[^a-z0-9]+", "_", Path(filename).stem.lower()).strip("_") or "document"
    import hashlib
    short = hashlib.sha1(filename.lower().encode("utf-8")).hexdigest()[:8]
    return f"{stem[:40]}_{short}"


class HybridVectorStore:
    """Manages multi-document indexed chunks, dense vectors (FAISS/Chroma/NumPy), BM25, and persistence."""

    def __init__(self, index_dir: Path, embedding_engine: EmbeddingEngine, preferred_backend: str = "auto") -> None:
        self.index_dir = index_dir
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.embedding_engine = embedding_engine
        self.preferred_backend = (preferred_backend or "auto").lower()

        self.chunks: List[DocumentChunk] = []
        self.embeddings: np.ndarray = np.zeros((0, 1), dtype=np.float32)
        self.bm25 = BM25Index()
        self.manifest: dict = {"documents": {}}
        self.backend_name: str = self._select_backend()

        self._faiss_index = None
        self._chroma_collection = None
        self._write_lock = threading.Lock()

    def _select_backend(self) -> str:
        if self.preferred_backend in {"auto", "faiss"}:
            try:
                import faiss  # noqa: F401
                return "faiss"
            except ImportError:
                if self.preferred_backend == "faiss":
                    logger.warning("faiss-cpu not installed; using built-in NumPy cosine vector store.")
        if self.preferred_backend == "chromadb":
            try:
                import chromadb  # noqa: F401
                return "chromadb"
            except ImportError:
                logger.warning("chromadb not installed; using built-in NumPy cosine vector store.")
        return "numpy-cosine"

    @property
    def is_ready(self) -> bool:
        return len(self.chunks) > 0 and self.embeddings.shape[0] == len(self.chunks)

    def _build_native_index(self) -> None:
        self._faiss_index = None
        self._chroma_collection = None
        if self.embeddings.shape[0] == 0:
            return

        if self.backend_name == "faiss":
            try:
                import faiss
                dim = int(self.embeddings.shape[1])
                index = faiss.IndexFlatIP(dim)
                index.add(self.embeddings.astype(np.float32))
                self._faiss_index = index
            except Exception as exc:
                logger.warning("FAISS index build failed (%s); falling back to numpy-cosine.", exc)
                self.backend_name = "numpy-cosine"

        elif self.backend_name == "chromadb":
            try:
                import chromadb
                client = chromadb.PersistentClient(path=str(self.index_dir / "chroma_db"))
                try:
                    client.delete_collection("academic_regulations")
                except Exception:
                    pass
                col = client.create_collection(
                    name="academic_regulations",
                    metadata={"hnsw:space": "cosine"},
                )
                col.add(
                    ids=[c.chunk_id for c in self.chunks],
                    embeddings=self.embeddings.tolist(),
                    documents=[c.text for c in self.chunks],
                    metadatas=[
                        {
                            "doc_name": c.doc_name,
                            "page_number": c.page_number,
                            "section_number": c.section_number,
                            "section_title": c.section_title,
                            "content_type": c.content_type,
                        }
                        for c in self.chunks
                    ],
                )
                self._chroma_collection = col
            except Exception as exc:
                logger.warning("ChromaDB index build failed (%s); falling back to numpy-cosine.", exc)
                self.backend_name = "numpy-cosine"

    def _refresh_aggregate_manifest(self) -> None:
        docs_map = self.manifest.setdefault("documents", {})
        total_pages = sum(int(d.get("total_pages", 0)) for d in docs_map.values())
        total_chunks = len(self.chunks)
        para_chunks = sum(1 for c in self.chunks if c.content_type == "paragraph")
        table_chunks = sum(1 for c in self.chunks if c.content_type == "table")
        total_tables = sum(int(d.get("tables_extracted", 0)) for d in docs_map.values())
        sections = {
            f"{c.doc_id}:{c.section_number}:{c.section_title}"
            for c in self.chunks
            if c.section_title
        }
        latest_doc = None
        if docs_map:
            latest = max(docs_map.values(), key=lambda d: d.get("last_indexed_at") or "")
            latest_doc = latest.get("filename")

        self.manifest.update(
            {
                "active_document": latest_doc,
                "documents_count": len(docs_map),
                "total_pages": total_pages,
                "total_chunks": total_chunks,
                "paragraph_chunks": para_chunks,
                "table_chunks": table_chunks,
                "tables_extracted": total_tables,
                "unique_sections": len(sections),
                "embedding_backend": self.embedding_engine.backend_name,
                "embedding_model": self.embedding_engine.model_name,
                "embedding_dimension": self.embedding_engine.dimension,
                "is_neural_embedding": self.embedding_engine.is_neural,
                "vector_backend": self.backend_name,
            }
        )

    def _migrate_legacy_manifest(self) -> None:
        """Backfill per-document metadata for older single-document indexes without re-embedding."""
        docs_map = self.manifest.setdefault("documents", {})
        if not self.chunks:
            return
        # Ensure every chunk has a doc_id
        for c in self.chunks:
            if not c.doc_id:
                c.doc_id = make_doc_id(c.doc_name)
        if not docs_map:
            by_doc: Dict[str, List[DocumentChunk]] = {}
            for c in self.chunks:
                by_doc.setdefault(c.doc_id, []).append(c)
            for did, dchunks in by_doc.items():
                fname = dchunks[0].doc_name
                docs_map[did] = {
                    "doc_id": did,
                    "filename": fname,
                    "file_hash": self.manifest.get("file_hash"),
                    "total_pages": int(self.manifest.get("total_pages", max(x.page_number for x in dchunks))),
                    "total_chunks": len(dchunks),
                    "paragraph_chunks": sum(1 for x in dchunks if x.content_type == "paragraph"),
                    "table_chunks": sum(1 for x in dchunks if x.content_type == "table"),
                    "tables_extracted": int(self.manifest.get("tables_extracted", sum(1 for x in dchunks if x.content_type == "table"))),
                    "unique_sections": len({f"{x.section_number}:{x.section_title}" for x in dchunks if x.section_title}),
                    "table_extractor": self.manifest.get("table_extractor", "pymupdf"),
                    "uploaded_at": self.manifest.get("last_indexed_at"),
                    "last_indexed_at": self.manifest.get("last_indexed_at"),
                    "status": "indexed",
                }
        self._refresh_aggregate_manifest()

    def index_chunks(self, chunks: List[DocumentChunk], manifest: dict) -> None:
        """Replace entire store with provided chunks (kept for backward compatibility)."""
        doc_name = manifest.get("active_document") or (chunks[0].doc_name if chunks else "document.pdf")
        did = manifest.get("doc_id") or make_doc_id(doc_name)
        for c in chunks:
            c.doc_id = did
        embeddings = self.embedding_engine.fit_documents([c.text for c in chunks])
        self.chunks = chunks
        self.embeddings = embeddings
        self.bm25.fit([c.text for c in chunks])
        self.manifest = {
            **manifest,
            "documents": {
                did: {
                    "doc_id": did,
                    "filename": doc_name,
                    "file_hash": manifest.get("file_hash"),
                    "total_pages": int(manifest.get("total_pages", 0)),
                    "total_chunks": len(chunks),
                    "paragraph_chunks": sum(1 for c in chunks if c.content_type == "paragraph"),
                    "table_chunks": sum(1 for c in chunks if c.content_type == "table"),
                    "tables_extracted": int(manifest.get("tables_extracted", 0)),
                    "unique_sections": int(manifest.get("unique_sections", 0)),
                    "table_extractor": manifest.get("table_extractor", "pymupdf"),
                    "uploaded_at": manifest.get("uploaded_at") or manifest.get("last_indexed_at"),
                    "last_indexed_at": manifest.get("last_indexed_at"),
                    "status": "indexed",
                }
            },
        }
        self._refresh_aggregate_manifest()
        self._build_native_index()
        self.save()

    def upsert_document(self, doc_id: str, new_chunks: List[DocumentChunk], doc_meta: dict) -> None:
        """Thread-safely insert or replace ONE document's chunks/vectors while preserving all other indexed PDFs."""
        with self._write_lock:
            for c in new_chunks:
                c.doc_id = doc_id

            keep_indices = [i for i, c in enumerate(self.chunks) if c.doc_id != doc_id]
            kept_chunks = [self.chunks[i] for i in keep_indices]

            if self.embedding_engine.is_neural:
                new_vecs = self.embedding_engine.fit_documents([c.text for c in new_chunks])
                if kept_chunks and self.embeddings.shape[0] == len(self.chunks) and self.embeddings.shape[1] == new_vecs.shape[1]:
                    kept_vecs = self.embeddings[keep_indices]
                    self.chunks = kept_chunks + new_chunks
                    self.embeddings = np.vstack([kept_vecs, new_vecs]).astype(np.float32)
                else:
                    self.chunks = new_chunks
                    self.embeddings = new_vecs
            else:
                all_chunks = kept_chunks + new_chunks
                self.chunks = all_chunks
                self.embeddings = self.embedding_engine.fit_documents([c.text for c in all_chunks])

            self.bm25.fit([c.text for c in self.chunks])
            docs_map = self.manifest.setdefault("documents", {})
            docs_map[doc_id] = {**doc_meta, "doc_id": doc_id, "status": "indexed"}
            self.manifest["last_indexed_at"] = doc_meta.get("last_indexed_at")
            self._refresh_aggregate_manifest()
            self._build_native_index()
            self.save()

    def remove_document(self, doc_id: str) -> bool:
        """Thread-safely remove a single document's chunks/vectors without affecting other indexed PDFs."""
        with self._write_lock:
            docs_map = self.manifest.setdefault("documents", {})
            existed_in_manifest = docs_map.pop(doc_id, None) is not None
            keep_indices = [i for i, c in enumerate(self.chunks) if c.doc_id != doc_id]
            removed_any = len(keep_indices) != len(self.chunks)

            if not existed_in_manifest and not removed_any:
                return False

            kept_chunks = [self.chunks[i] for i in keep_indices]
            if not kept_chunks:
                self.clear()
                return True

            self.chunks = kept_chunks
            if self.embedding_engine.is_neural and self.embeddings.shape[0] >= max(keep_indices) + 1:
                self.embeddings = self.embeddings[keep_indices].astype(np.float32)
            else:
                self.embeddings = self.embedding_engine.fit_documents([c.text for c in kept_chunks])

            self.bm25.fit([c.text for c in self.chunks])
            self._refresh_aggregate_manifest()
            self._build_native_index()
            self.save()
            return True

    def get_indexed_documents(self) -> List[dict]:
        docs_map = self.manifest.get("documents", {})
        items = list(docs_map.values())
        items.sort(key=lambda d: d.get("last_indexed_at") or "", reverse=True)
        return items

    def resolve_doc_id(self, identifier: str) -> Optional[str]:
        if not identifier:
            return None
        target = identifier.strip()
        docs_map = self.manifest.get("documents", {})
        if target in docs_map:
            return target
        tl = target.lower()
        for did, meta in docs_map.items():
            if (meta.get("filename") or "").lower() == tl:
                return did
        return None

    def save(self) -> None:
        chunks_path = self.index_dir / "chunks.json"
        vec_path = self.index_dir / "vectors.npy"
        manifest_path = self.index_dir / "manifest.json"
        tfidf_path = self.index_dir / "tfidf.pkl"

        with chunks_path.open("w", encoding="utf-8") as f:
            json.dump([c.model_dump() for c in self.chunks], f, ensure_ascii=False, indent=2)

        np.save(str(vec_path), self.embeddings)

        tfidf = self.embedding_engine.get_state_for_persistence()
        if tfidf is not None:
            with tfidf_path.open("wb") as f:
                pickle.dump(tfidf, f)
        elif tfidf_path.exists():
            tfidf_path.unlink(missing_ok=True)

        with manifest_path.open("w", encoding="utf-8") as f:
            json.dump(self.manifest, f, ensure_ascii=False, indent=2)

    def load(self) -> bool:
        chunks_path = self.index_dir / "chunks.json"
        vec_path = self.index_dir / "vectors.npy"
        manifest_path = self.index_dir / "manifest.json"
        tfidf_path = self.index_dir / "tfidf.pkl"

        if not (chunks_path.exists() and vec_path.exists() and manifest_path.exists()):
            return False

        try:
            with manifest_path.open("r", encoding="utf-8") as f:
                manifest = json.load(f)
            with chunks_path.open("r", encoding="utf-8") as f:
                raw_chunks = json.load(f)
            embeddings = np.load(str(vec_path)).astype(np.float32)

            if len(raw_chunks) == 0 or embeddings.shape[0] != len(raw_chunks):
                return False

            saved_emb_backend = manifest.get("embedding_backend", "")
            saved_emb_model = manifest.get("embedding_model", "")
            if saved_emb_backend == "tfidf-offline" and tfidf_path.exists():
                with tfidf_path.open("rb") as f:
                    tfidf = pickle.load(f)
                self.embedding_engine.restore_state(tfidf, saved_emb_backend, saved_emb_model)
            elif saved_emb_backend and saved_emb_backend != self.embedding_engine.backend_name:
                logger.warning(
                    "Stored index used embedding backend '%s' but current engine is '%s'. Re-indexing recommended.",
                    saved_emb_backend,
                    self.embedding_engine.backend_name,
                )
                return False

            self.chunks = [DocumentChunk(**item) for item in raw_chunks]
            self.embeddings = embeddings
            self.manifest = manifest
            self._migrate_legacy_manifest()
            self.bm25.fit([c.text for c in self.chunks])
            self._build_native_index()
            logger.info(
                "Loaded vector index: %d chunks across %d document(s) (%s)",
                len(self.chunks),
                len(self.manifest.get("documents", {})),
                self.backend_name,
            )
            return True
        except Exception as exc:
            logger.error("Failed to load vector index: %s", exc)
            return False

    def clear(self) -> None:
        self.chunks = []
        self.embeddings = np.zeros((0, 1), dtype=np.float32)
        self.bm25 = BM25Index()
        self.manifest = {"documents": {}}
        self._faiss_index = None
        self._chroma_collection = None
        for fname in ("chunks.json", "vectors.npy", "manifest.json", "tfidf.pkl"):
            (self.index_dir / fname).unlink(missing_ok=True)

    def _semantic_scores(self, query: str) -> np.ndarray:
        n = len(self.chunks)
        if n == 0:
            return np.zeros(0, dtype=np.float32)
        q_vec = self.embedding_engine.encode_query(query).astype(np.float32)
        if q_vec.shape[0] != self.embeddings.shape[1]:
            return np.zeros(n, dtype=np.float32)

        if self._faiss_index is not None:
            scores, indices = self._faiss_index.search(q_vec.reshape(1, -1), n)
            out = np.zeros(n, dtype=np.float32)
            for s, idx in zip(scores[0], indices[0]):
                if idx >= 0:
                    out[idx] = float(s)
            return np.clip(out, 0.0, 1.0)

        dots = self.embeddings @ q_vec
        return np.clip(dots.astype(np.float32), 0.0, 1.0)

    def search(
        self,
        query: str,
        top_k: int = 6,
        hybrid_alpha: float = 0.65,
        candidate_multiplier: int = 3,
        allowed_doc_ids: Optional[List[str]] = None,
    ) -> List[SearchHit]:
        """Hybrid dense-vector + BM25 search with Reciprocal Rank Fusion and optional document filter."""
        if not self.is_ready:
            return []

        sem_scores = self._semantic_scores(query)
        lex_raw = self.bm25.scores(query)

        # Apply strict document scope mask (zero cross-document contamination!)
        allowed_set = set(allowed_doc_ids) if allowed_doc_ids is not None else None
        if allowed_set is not None:
            if not allowed_set:
                return []
            doc_mask = np.array([c.doc_id in allowed_set for c in self.chunks], dtype=bool)
            if not np.any(doc_mask):
                return []
            sem_scores = np.where(doc_mask, sem_scores, 0.0)
            lex_raw = np.where(doc_mask, lex_raw, 0.0)
        else:
            doc_mask = np.ones(len(self.chunks), dtype=bool)

        max_lex = float(np.max(lex_raw)) if lex_raw.size else 0.0
        lex_norm = (lex_raw / max_lex) if max_lex > 0 else np.zeros_like(lex_raw)

        # Reciprocal Rank Fusion boosts agreement between semantic and lexical signals
        n = len(self.chunks)
        sem_order = np.argsort(-sem_scores)
        lex_order = np.argsort(-lex_raw)
        rrf_scores = np.zeros(n, dtype=np.float32)
        k_rrf = 30.0
        for rank, idx in enumerate(sem_order):
            if doc_mask[idx] and sem_scores[idx] > 0.0:
                rrf_scores[idx] += hybrid_alpha / (k_rrf + rank + 1)
        if max_lex > 0:
            for rank, idx in enumerate(lex_order):
                if doc_mask[idx] and lex_raw[idx] > 0:
                    rrf_scores[idx] += (1.0 - hybrid_alpha) / (k_rrf + rank + 1)

        max_rrf = float(np.max(rrf_scores)) if rrf_scores.size else 1.0
        rrf_norm = rrf_scores / max(max_rrf, 1e-6)

        # Weighted fusion score stays calibrated in [0, 1]
        weighted = hybrid_alpha * sem_scores + (1.0 - hybrid_alpha) * lex_norm
        has_signal = doc_mask & ((sem_scores > 0.01) | (lex_raw > 0.0))
        combined = np.where(has_signal, 0.78 * weighted + 0.22 * rrf_norm, 0.0)

        # Fast O(n) top-k selection using argpartition instead of sorting entire corpus
        limit = min(n, max(top_k * candidate_multiplier, top_k))
        if n > limit:
            cand_idx = np.argpartition(-combined, limit)[:limit]
            top_indices = cand_idx[np.argsort(-combined[cand_idx])]
        else:
            top_indices = np.argsort(-combined)[:limit]

        hits: List[SearchHit] = []
        for idx in top_indices:
            c_score = float(np.clip(combined[int(idx)], 0.0, 1.0))
            if c_score <= 0.0 or not doc_mask[int(idx)]:
                continue
            hits.append(
                SearchHit(
                    chunk=self.chunks[int(idx)],
                    combined_score=c_score,
                    semantic_score=float(sem_scores[int(idx)]),
                    lexical_score=float(lex_norm[int(idx)]),
                )
            )
        return hits

    def info(self) -> dict:
        return {
            "backend": self.backend_name,
            "is_ready": self.is_ready,
            "documents_count": len(self.manifest.get("documents", {})),
            "total_chunks": len(self.chunks),
            "active_document": self.manifest.get("active_document"),
            "dimension": int(self.embeddings.shape[1]) if self.is_ready else 0,
        }
