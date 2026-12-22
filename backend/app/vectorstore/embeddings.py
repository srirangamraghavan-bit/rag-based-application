"""Embedding generation using SentenceTransformers, HuggingFace Transformers, or offline TF-IDF fallback."""
from __future__ import annotations

import logging
import threading
from collections import OrderedDict
from typing import List, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

logger = logging.getLogger(__name__)


class EmbeddingEngine:
    """Unified dense/sparse embedding generator with truthful backend reporting and LRU query cache."""

    def __init__(
        self,
        provider: str = "auto",
        model_name: str = "BAAI/bge-small-en-v1.5",
        allow_download: bool = True,
        query_cache_size: int = 256,
    ) -> None:
        self.requested_provider = (provider or "auto").lower()
        self.requested_model = model_name
        self.allow_download = allow_download
        self._query_cache_size = max(16, query_cache_size)
        self._query_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._cache_lock = threading.Lock()
        self.cache_hits: int = 0
        self.cache_misses: int = 0

        self.backend_name: str = "uninitialized"
        self.model_name: str = model_name
        self.is_neural: bool = False
        self.dimension: int = 0

        self._st_model = None
        self._hf_tokenizer = None
        self._hf_model = None
        self._torch = None
        self._tfidf: Optional[TfidfVectorizer] = None

        self._initialize()

    def _initialize(self) -> None:
        if self.requested_provider == "tfidf":
            self._activate_tfidf()
            return

        if self.requested_provider in {"auto", "sentence-transformers"}:
            if self._try_sentence_transformers():
                return

        if self.requested_provider in {"auto", "transformers"}:
            if self._try_hf_transformers():
                return

        logger.warning(
            "Dense neural embedding model '%s' unavailable; activating offline TF-IDF embedding backend.",
            self.requested_model,
        )
        self._activate_tfidf()

    def _try_sentence_transformers(self) -> bool:
        try:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(
                self.requested_model,
                local_files_only=not self.allow_download,
            )
            self._st_model = model
            self.backend_name = "sentence-transformers"
            self.model_name = self.requested_model
            self.is_neural = True
            self.dimension = int(model.get_sentence_embedding_dimension())
            logger.info("Loaded SentenceTransformer model %s (dim=%d)", self.model_name, self.dimension)
            return True
        except Exception as exc:
            logger.info("SentenceTransformer unavailable: %s", exc)
            return False

    def _try_hf_transformers(self) -> bool:
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer

            candidates = [self.requested_model]
            if self.requested_model != "sentence-transformers/all-MiniLM-L6-v2":
                candidates.append("sentence-transformers/all-MiniLM-L6-v2")

            # Always try local HuggingFace cache first for instant, offline-safe startup
            local_modes = [True, False] if self.allow_download else [True]
            for local_only in local_modes:
                for candidate in candidates:
                    try:
                        tok = AutoTokenizer.from_pretrained(candidate, local_files_only=local_only)
                        mdl = AutoModel.from_pretrained(candidate, local_files_only=local_only)
                        mdl.eval()
                        self._torch = torch
                        self._hf_tokenizer = tok
                        self._hf_model = mdl
                        self.backend_name = "transformers"
                        self.model_name = candidate
                        self.is_neural = True
                        self.dimension = int(mdl.config.hidden_size)
                        logger.info(
                            "Loaded HuggingFace transformer encoder %s (dim=%d, local_only=%s)",
                            candidate,
                            self.dimension,
                            local_only,
                        )
                        return True
                    except Exception as inner:
                        logger.info(
                            "Could not load HF model %s (local_only=%s): %s",
                            candidate,
                            local_only,
                            inner,
                        )
            return False
        except Exception as exc:
            logger.info("Transformers embedding backend unavailable: %s", exc)
            return False

    def _activate_tfidf(self) -> None:
        self.backend_name = "tfidf-offline"
        self.model_name = "scikit-learn TF-IDF (word+bigram, sublinear TF)"
        self.is_neural = False
        self._tfidf = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=1,
            max_features=12000,
        )

    def _bge_query_prefix(self, text: str) -> str:
        if "bge" in self.model_name.lower() and self.is_neural:
            return f"Represent this sentence for searching relevant passages: {text}"
        return text

    def _mean_pool_encode(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        torch = self._torch
        use_cls = "bge" in self.model_name.lower()
        all_vecs: List[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch = texts[i : i + batch_size]
                encoded = self._hf_tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                )
                outputs = self._hf_model(**encoded)
                token_embeddings = outputs.last_hidden_state
                if use_cls:
                    # BGE models (e.g. BAAI/bge-small-en-v1.5) are trained with CLS pooling
                    pooled = token_embeddings[:, 0]
                else:
                    mask = encoded["attention_mask"].unsqueeze(-1).expand(token_embeddings.size()).float()
                    summed = torch.sum(token_embeddings * mask, dim=1)
                    counts = torch.clamp(mask.sum(dim=1), min=1e-9)
                    pooled = summed / counts
                pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
                all_vecs.append(pooled.cpu().numpy().astype(np.float32))
        return np.vstack(all_vecs) if all_vecs else np.zeros((0, self.dimension), dtype=np.float32)

    def fit_documents(self, texts: List[str]) -> np.ndarray:
        """Fit (if sparse) and encode all document chunks, returning L2-normalized float32 matrix."""
        if not texts:
            return np.zeros((0, max(1, self.dimension)), dtype=np.float32)

        if self.backend_name == "sentence-transformers" and self._st_model is not None:
            vecs = self._st_model.encode(
                texts, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True
            )
            arr = np.asarray(vecs, dtype=np.float32)
            self.dimension = int(arr.shape[1])
            return arr

        if self.backend_name == "transformers" and self._hf_model is not None:
            arr = self._mean_pool_encode(texts)
            self.dimension = int(arr.shape[1])
            return arr

        # TF-IDF offline fallback
        self.clear_query_cache()
        if self._tfidf is None:
            self._activate_tfidf()
        mat = self._tfidf.fit_transform(texts)
        arr = mat.toarray().astype(np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        arr = arr / norms
        self.dimension = int(arr.shape[1])
        return arr

    def clear_query_cache(self) -> None:
        with self._cache_lock:
            self._query_cache.clear()

    def encode_query(self, query: str) -> np.ndarray:
        """Encode a single search query into a normalized float32 vector (LRU cached)."""
        cache_key = f"{self.backend_name}:{self.model_name}:{query.strip().lower()}"
        with self._cache_lock:
            cached = self._query_cache.get(cache_key)
            if cached is not None:
                self._query_cache.move_to_end(cache_key)
                self.cache_hits += 1
                return cached

        if self.backend_name == "sentence-transformers" and self._st_model is not None:
            vec = self._st_model.encode(
                [self._bge_query_prefix(query)],
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
            result = np.asarray(vec[0], dtype=np.float32)
        elif self.backend_name == "transformers" and self._hf_model is not None:
            arr = self._mean_pool_encode([self._bge_query_prefix(query)])
            result = arr[0]
        else:
            if self._tfidf is None or not hasattr(self._tfidf, "vocabulary_"):
                raise RuntimeError("TF-IDF embedding engine is not fitted yet. Index a document first.")
            vec = self._tfidf.transform([query]).toarray()[0].astype(np.float32)
            norm = float(np.linalg.norm(vec))
            if norm > 0:
                vec /= norm
            result = vec

        with self._cache_lock:
            self.cache_misses += 1
            self._query_cache[cache_key] = result
            self._query_cache.move_to_end(cache_key)
            while len(self._query_cache) > self._query_cache_size:
                self._query_cache.popitem(last=False)
        return result

    def get_state_for_persistence(self) -> Optional[TfidfVectorizer]:
        return self._tfidf if self.backend_name == "tfidf-offline" else None

    def restore_state(self, tfidf: Optional[TfidfVectorizer], backend_name: str, model_name: str) -> None:
        if backend_name == "tfidf-offline" and tfidf is not None:
            self._tfidf = tfidf
            self.backend_name = backend_name
            self.model_name = model_name
            self.is_neural = False
            self.dimension = len(tfidf.vocabulary_) if hasattr(tfidf, "vocabulary_") else 0

    def info(self) -> dict:
        return {
            "backend": self.backend_name,
            "model": self.model_name,
            "is_neural": self.is_neural,
            "dimension": self.dimension,
            "query_cache_size": len(self._query_cache),
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
        }
