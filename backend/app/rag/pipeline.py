"""Complete Retrieval-Augmented Generation (RAG) orchestrator."""
from __future__ import annotations

import logging
import re
import time
from typing import List, Optional, Tuple

from app.config import Settings, UNAVAILABLE_MESSAGE
from app.llm.client import LLMClient, LLMUnavailableError
from app.models.schemas import ChatMessage, ChatResponse
from app.rag.citations import hits_to_citations, parse_and_enforce_format, unique_source_documents
from app.rag.conversation import ConversationStore
from app.rag.prompts import (
    PROMPT_INJECTION_PATTERNS,
    QUERY_UNDERSTANDING_SYSTEM_PROMPT,
    RAG_ANSWER_SYSTEM_PROMPT,
)
from app.rag.reranker import rerank_hits
from app.vectorstore.store import HybridVectorStore, SearchHit, tokenize

logger = logging.getLogger(__name__)

_FOLLOWUP_MARKERS = {
    "it", "its", "that", "this", "those", "these", "they", "them", "their",
    "what about", "how about", "and if", "then what", "same", "above", "else",
    "otherwise", "more", "explain more", "what happens if",
}

_INJECTION_COMPILED = [re.compile(p, re.IGNORECASE) for p in PROMPT_INJECTION_PATTERNS]


def _detect_prompt_injection(question: str) -> bool:
    return any(p.search(question) for p in _INJECTION_COMPILED)


def _needs_rewrite(question: str, history: List[ChatMessage]) -> bool:
    if not history:
        return False
    ql = question.lower().strip()
    if len(ql.split()) <= 7:
        return True
    return any(re.search(rf"\b{re.escape(m)}\b", ql) for m in _FOLLOWUP_MARKERS)


def _build_context_block(hits: List[SearchHit]) -> str:
    """Compact, high-signal context block preserving 100% factual content, source, section, and page."""
    blocks: List[str] = []
    for idx, hit in enumerate(hits, start=1):
        c = hit.chunk
        sec_label = (
            f"Section {c.section_number} - {c.section_title}"
            if c.section_number and c.section_number != "General"
            else c.section_title
        )
        if c.subsection and c.subsection.lower() not in sec_label.lower():
            sec_label = f"{sec_label} > {c.subsection}"
        content_tag = "TABLE" if c.content_type == "table" else "TEXT"
        if c.content_type == "table" and c.raw_markdown:
            body = c.raw_markdown
        else:
            # Strip duplicated leading [Section ... | Page ...] prefix already shown in header
            body = re.sub(r"^\[[^\]]+\](?:\s*\[TABLE\])?\s*", "", c.text).strip()
        blocks.append(
            f"[P{idx}|{content_tag}] Doc: {c.doc_name} | Sec: {sec_label} | Page: {c.page_number}\n{body}"
        )
    return "\n\n".join(blocks)


def _format_history_for_rewrite(history: List[ChatMessage]) -> str:
    lines: List[str] = []
    for msg in history[-6:]:
        role = "Student" if msg.role == "user" else "Assistant"
        content = msg.answer if (msg.role == "assistant" and msg.answer) else msg.content
        if len(content) > 260:
            content = content[:257] + "..."
        lines.append(f"{role}: {content}")
    return "\n".join(lines)


class RAGPipeline:
    """Implements the full end-to-end RAG pipeline with strict document grounding."""

    def __init__(
        self,
        settings: Settings,
        vector_store: HybridVectorStore,
        llm_client: LLMClient,
        conversations: ConversationStore,
    ) -> None:
        self.settings = settings
        self.vector_store = vector_store
        self.llm_client = llm_client
        self.conversations = conversations

    def _understand_and_rewrite(
        self,
        question: str,
        history: List[ChatMessage],
        warnings: List[str],
    ) -> str:
        """Skip redundant LLM rewrite for standalone questions; invoke LLM only for contextual follow-ups."""
        if not _needs_rewrite(question, history):
            return question

        llm_info = self.llm_client.info()
        if not llm_info["configured"]:
            last_user = next((m.content for m in reversed(history) if m.role == "user"), "")
            return f"{last_user} {question}".strip() if last_user else question

        try:
            history_str = _format_history_for_rewrite(history[-4:])
            user_prompt = (
                f"History:\n{history_str}\n\n"
                f"Follow-up question: {question}\n"
                "Standalone search query:"
            )
            rewritten = self.llm_client.generate(
                system_prompt=QUERY_UNDERSTANDING_SYSTEM_PROMPT,
                messages=[{"role": "user", "content": user_prompt}],
                temperature=0.0,
                max_tokens=64,
            )
            clean = re.sub(r"^[\"']|[\"']$", "", rewritten.splitlines()[0].strip())
            if 3 <= len(clean) <= 240:
                return clean
        except Exception as exc:
            logger.info("Query rewrite skipped due to LLM error: %s", exc)
            warnings.append("Query rewriting fell back to original phrasing.")
        return question

    def _validate_context(
        self,
        query: str,
        hits: List[SearchHit],
        threshold: float,
    ) -> Tuple[List[SearchHit], float]:
        """Filter retrieved chunks by similarity threshold and minimum grounding signal."""
        if not hits:
            return [], 0.0

        top_score = hits[0].combined_score
        # Adapt threshold slightly when using sparse TF-IDF offline vectors
        eff_threshold = threshold
        if not self.vector_store.embedding_engine.is_neural:
            eff_threshold = min(threshold, 0.16)

        filtered = [h for h in hits if h.combined_score >= eff_threshold]
        # Require at least minimal semantic or lexical overlap on the best chunk
        if not filtered:
            return [], round(top_score, 3)

        best = filtered[0]
        if best.semantic_score < 0.08 and best.lexical_score < 0.12:
            return [], round(top_score, 3)

        # Extra check for completely off-topic questions (no shared terms & low dense sim)
        q_toks = set(tokenize(query))
        if q_toks:
            top_text_toks = set(tokenize(" ".join(h.chunk.text for h in filtered[:3])))
            has_term_overlap = bool(q_toks & top_text_toks)
            if not has_term_overlap and (
                not self.vector_store.embedding_engine.is_neural or best.semantic_score < 0.48
            ):
                return [], round(top_score, 3)

        return filtered, round(top_score, 3)

    def _resolve_allowed_doc_ids(
        self,
        search_mode: str,
        selected_document: Optional[str],
        document_ids: Optional[List[str]],
    ) -> Tuple[Optional[List[str]], Optional[str]]:
        """Resolve strict document filter list from request mode."""
        if search_mode == "selected":
            target = selected_document or (document_ids[0] if document_ids else None)
            if not target:
                return [], None
            did = self.vector_store.resolve_doc_id(target)
            if not did:
                return [], target
            fname = self.vector_store.manifest.get("documents", {}).get(did, {}).get("filename", target)
            return [did], fname

        if document_ids:
            resolved = [
                d for d in (self.vector_store.resolve_doc_id(x) for x in document_ids) if d
            ]
            return list(dict.fromkeys(resolved)), None

        return None, None

    def answer_question(
        self,
        question: str,
        session_id: Optional[str] = None,
        search_mode: str = "all",
        selected_document: Optional[str] = None,
        document_ids: Optional[List[str]] = None,
        top_k: Optional[int] = None,
        similarity_threshold: Optional[float] = None,
        rerank_enabled: Optional[bool] = None,
    ) -> ChatResponse:
        t0 = time.perf_counter()
        warnings: List[str] = []
        clean_q = re.sub(r"\s+", " ", question).strip()

        sid = self.conversations.get_or_create_session(session_id)
        history = self.conversations.get_recent_window(sid)

        k = top_k or self.settings.top_k
        threshold = self.settings.similarity_threshold if similarity_threshold is None else similarity_threshold
        use_rerank = self.settings.rerank_enabled if rerank_enabled is None else rerank_enabled

        # Save user message to conversation history
        self.conversations.add_message(sid, ChatMessage(role="user", content=clean_q))

        llm_info = self.llm_client.info()
        emb_info = self.vector_store.embedding_engine.info()

        # Guard 1: Knowledge base must be indexed
        if not self.vector_store.is_ready:
            msg = (
                "The knowledge base is empty. "
                "Please upload and index a PDF document in the Admin Dashboard first."
            )
            self.conversations.add_message(
                sid, ChatMessage(role="assistant", content=msg, answer=msg, is_grounded=False, is_unavailable=True)
            )
            return ChatResponse(
                session_id=sid,
                question=clean_q,
                rewritten_query=clean_q,
                formatted_response=msg,
                answer=msg,
                source="None",
                pdf_page="N/A",
                search_mode=search_mode,
                selected_document=selected_document,
                confidence=0.0,
                is_grounded=False,
                is_unavailable=True,
                llm_provider=str(llm_info["provider"]),
                llm_model=str(llm_info["model"]),
                embedding_backend=str(emb_info["backend"]),
                vector_backend=self.vector_store.backend_name,
                latency_ms=int((time.perf_counter() - t0) * 1000),
                warnings=["Knowledge base is not indexed yet."],
            )

        allowed_doc_ids, resolved_doc_name = self._resolve_allowed_doc_ids(
            search_mode=search_mode,
            selected_document=selected_document,
            document_ids=document_ids,
        )
        if allowed_doc_ids is not None and len(allowed_doc_ids) == 0:
            msg = (
                f"The selected document '{selected_document or ''}' is not indexed in the knowledge base."
                if search_mode == "selected"
                else "No matching indexed documents were selected."
            )
            self.conversations.add_message(
                sid, ChatMessage(role="assistant", content=msg, answer=msg, is_grounded=False, is_unavailable=True)
            )
            return ChatResponse(
                session_id=sid,
                question=clean_q,
                rewritten_query=clean_q,
                formatted_response=msg,
                answer=msg,
                source="None",
                pdf_page="N/A",
                search_mode=search_mode,
                selected_document=selected_document,
                confidence=0.0,
                is_grounded=False,
                is_unavailable=True,
                llm_provider=str(llm_info["provider"]),
                llm_model=str(llm_info["model"]),
                embedding_backend=str(emb_info["backend"]),
                vector_backend=self.vector_store.backend_name,
                latency_ms=int((time.perf_counter() - t0) * 1000),
            )

        # Guard 2: Prompt injection defense
        if _detect_prompt_injection(clean_q):
            warnings.append("Potential prompt-injection phrasing detected; enforced strict document-only policy.")

        # Stage 1 & 2: LLM Question Understanding & Conversational Query Rewriting
        rewritten = self._understand_and_rewrite(clean_q, history, warnings)

        # Stage 3 & 4: Query Embedding + Hybrid Vector/BM25 Search (strictly scoped to allowed_doc_ids!)
        raw_hits = self.vector_store.search(
            query=rewritten,
            top_k=k,
            hybrid_alpha=self.settings.hybrid_alpha,
            candidate_multiplier=3,
            allowed_doc_ids=allowed_doc_ids,
        )

        # Also search with original phrasing if rewrite differed significantly and union top hits
        if rewritten.lower() != clean_q.lower():
            orig_hits = self.vector_store.search(
                query=clean_q,
                top_k=k,
                hybrid_alpha=self.settings.hybrid_alpha,
                candidate_multiplier=2,
                allowed_doc_ids=allowed_doc_ids,
            )
            best_by_id = {h.chunk.chunk_id: h for h in raw_hits}
            for h in orig_hits:
                prev = best_by_id.get(h.chunk.chunk_id)
                if prev is None or h.combined_score > prev.combined_score:
                    best_by_id[h.chunk.chunk_id] = h
            raw_hits = sorted(best_by_id.values(), key=lambda x: x.combined_score, reverse=True)

        # Stage 5: Optional Metadata & Table-Aware Reranking
        ranked_hits = rerank_hits(rewritten, raw_hits, top_k=k) if use_rerank else raw_hits[:k]

        # Stage 6: Context Validation & Grounding Gate
        validated_hits, confidence = self._validate_context(rewritten, ranked_hits, threshold=threshold)
        citations = hits_to_citations(validated_hits)

        if not validated_hits:
            self.conversations.add_message(
                sid,
                ChatMessage(
                    role="assistant",
                    content=UNAVAILABLE_MESSAGE,
                    answer=UNAVAILABLE_MESSAGE,
                    source="None",
                    pdf_page="N/A",
                    citations=[],
                    rewritten_query=rewritten,
                    confidence=confidence,
                    is_grounded=True,
                    is_unavailable=True,
                ),
            )
            return ChatResponse(
                session_id=sid,
                question=clean_q,
                rewritten_query=rewritten,
                formatted_response=UNAVAILABLE_MESSAGE,
                answer=UNAVAILABLE_MESSAGE,
                source="None",
                pdf_page="N/A",
                citations=[],
                confidence=confidence,
                is_grounded=True,
                is_unavailable=True,
                llm_provider=str(llm_info["provider"]),
                llm_model=str(llm_info["model"]),
                embedding_backend=str(emb_info["backend"]),
                vector_backend=self.vector_store.backend_name,
                retrieval_count=0,
                latency_ms=int((time.perf_counter() - t0) * 1000),
                warnings=warnings,
            )

        # Stage 7: Pre-trained LLM Answer Generation (strictly grounded in validated_hits)
        context_block = _build_context_block(validated_hits)
        user_payload = (
            f"<DOCUMENT_CONTEXT>\n{context_block}\n</DOCUMENT_CONTEXT>\n\n"
            f"<STUDENT_QUESTION>\n{clean_q}\n</STUDENT_QUESTION>\n\n"
            f"Interpreted search intent: {rewritten}\n"
            "Remember: Answer ONLY from <DOCUMENT_CONTEXT> using the required ANSWER / SOURCE DOCUMENT / SECTION / PAGE format."
        )

        # Include at most 2 brief prior turns when answering a follow-up (never overrides context)
        llm_messages = []
        if _needs_rewrite(clean_q, history):
            for msg in history[-2:]:
                content = msg.answer if (msg.role == "assistant" and msg.answer) else msg.content
                llm_messages.append({"role": msg.role, "content": content[:320]})
        llm_messages.append({"role": "user", "content": user_payload})

        try:
            raw_answer = self.llm_client.generate(
                system_prompt=RAG_ANSWER_SYSTEM_PROMPT,
                messages=llm_messages,
            )
        except LLMUnavailableError as exc:
            raise RuntimeError(str(exc)) from exc

        # Stage 8: Strict Citation Parsing & Verification
        formatted, answer_text, source_str, pdf_page_str, is_unavail = parse_and_enforce_format(
            raw_answer, citations
        )

        if is_unavail:
            citations = []

        doc_names = [d.strip() for d in re.search(r"SOURCE\s*DOCUMENT\s*:\s*(.*?)(?=\n\s*SECTION\s*:|\Z)", formatted, re.I | re.S).group(1).split(",") if d.strip()] if (not is_unavail and "SOURCE DOCUMENT:" in formatted) else []
        if not doc_names:
            doc_names = unique_source_documents(citations)
        doc_name_str = ", ".join(doc_names)
        self.conversations.add_message(
            sid,
            ChatMessage(
                role="assistant",
                content=formatted,
                answer=answer_text,
                source=source_str,
                source_document=doc_name_str,
                source_documents=doc_names,
                pdf_page=pdf_page_str,
                search_mode=search_mode,
                selected_document=resolved_doc_name or selected_document,
                citations=citations,
                rewritten_query=rewritten,
                confidence=confidence,
                is_grounded=True,
                is_unavailable=is_unavail,
            ),
        )

        return ChatResponse(
            session_id=sid,
            question=clean_q,
            rewritten_query=rewritten,
            formatted_response=formatted,
            answer=answer_text,
            source=source_str,
            source_document=doc_name_str,
            source_documents=doc_names,
            section=source_str,
            pdf_page=pdf_page_str,
            search_mode=search_mode,
            selected_document=resolved_doc_name or selected_document,
            citations=citations,
            confidence=confidence,
            is_grounded=True,
            is_unavailable=is_unavail,
            llm_provider=str(self.llm_client.provider),
            llm_model=str(self.llm_client.model),
            embedding_backend=str(emb_info["backend"]),
            vector_backend=self.vector_store.backend_name,
            retrieval_count=len(citations),
            latency_ms=int((time.perf_counter() - t0) * 1000),
            warnings=warnings,
        )

    def answer_question_stream(
        self,
        question: str,
        session_id: Optional[str] = None,
        search_mode: str = "all",
        selected_document: Optional[str] = None,
        document_ids: Optional[List[str]] = None,
        top_k: Optional[int] = None,
        similarity_threshold: Optional[float] = None,
        rerank_enabled: Optional[bool] = None,
    ):
        """Stream RAG response events (meta -> token* -> done) for instant perceived responsiveness."""
        t0 = time.perf_counter()
        warnings: List[str] = []
        clean_q = re.sub(r"\s+", " ", question).strip()

        sid = self.conversations.get_or_create_session(session_id)
        history = self.conversations.get_recent_window(sid)

        k = top_k or self.settings.top_k
        threshold = self.settings.similarity_threshold if similarity_threshold is None else similarity_threshold
        use_rerank = self.settings.rerank_enabled if rerank_enabled is None else rerank_enabled

        self.conversations.add_message(sid, ChatMessage(role="user", content=clean_q))
        llm_info = self.llm_client.info()
        emb_info = self.vector_store.embedding_engine.info()

        def _emit_unavailable(msg: str, is_grounded: bool = True, conf: float = 0.0, rewritten_q: str = clean_q):
            self.conversations.add_message(
                sid,
                ChatMessage(
                    role="assistant",
                    content=msg,
                    answer=msg,
                    source="None",
                    pdf_page="N/A",
                    citations=[],
                    rewritten_query=rewritten_q,
                    confidence=conf,
                    is_grounded=is_grounded,
                    is_unavailable=True,
                ),
            )
            return {
                "type": "done",
                "session_id": sid,
                "question": clean_q,
                "rewritten_query": rewritten_q,
                "formatted_response": msg,
                "answer": msg,
                "source": "None",
                "source_document": "",
                "source_documents": [],
                "section": "None",
                "pdf_page": "N/A",
                "search_mode": search_mode,
                "selected_document": selected_document,
                "citations": [],
                "confidence": conf,
                "is_grounded": is_grounded,
                "is_unavailable": True,
                "latency_ms": int((time.perf_counter() - t0) * 1000),
                "ttft_ms": int((time.perf_counter() - t0) * 1000),
                "warnings": warnings,
            }

        if not self.vector_store.is_ready:
            yield _emit_unavailable(
                "The knowledge base is empty. Please upload and index a PDF document in the Admin Dashboard first.",
                is_grounded=False,
            )
            return

        allowed_doc_ids, resolved_doc_name = self._resolve_allowed_doc_ids(
            search_mode=search_mode,
            selected_document=selected_document,
            document_ids=document_ids,
        )
        if allowed_doc_ids is not None and len(allowed_doc_ids) == 0:
            yield _emit_unavailable(
                f"The selected document '{selected_document or ''}' is not indexed in the knowledge base."
                if search_mode == "selected"
                else "No matching indexed documents were selected.",
                is_grounded=False,
            )
            return

        if _detect_prompt_injection(clean_q):
            warnings.append("Potential prompt-injection phrasing detected; enforced strict document-only policy.")

        rewritten = self._understand_and_rewrite(clean_q, history, warnings)

        raw_hits = self.vector_store.search(
            query=rewritten,
            top_k=k,
            hybrid_alpha=self.settings.hybrid_alpha,
            candidate_multiplier=3,
            allowed_doc_ids=allowed_doc_ids,
        )
        if rewritten.lower() != clean_q.lower():
            orig_hits = self.vector_store.search(
                query=clean_q,
                top_k=k,
                hybrid_alpha=self.settings.hybrid_alpha,
                candidate_multiplier=2,
                allowed_doc_ids=allowed_doc_ids,
            )
            best_by_id = {h.chunk.chunk_id: h for h in raw_hits}
            for h in orig_hits:
                prev = best_by_id.get(h.chunk.chunk_id)
                if prev is None or h.combined_score > prev.combined_score:
                    best_by_id[h.chunk.chunk_id] = h
            raw_hits = sorted(best_by_id.values(), key=lambda x: x.combined_score, reverse=True)

        ranked_hits = rerank_hits(rewritten, raw_hits, top_k=k) if use_rerank else raw_hits[:k]
        validated_hits, confidence = self._validate_context(rewritten, ranked_hits, threshold=threshold)
        citations = hits_to_citations(validated_hits)

        if not validated_hits:
            yield _emit_unavailable(UNAVAILABLE_MESSAGE, is_grounded=True, conf=confidence, rewritten_q=rewritten)
            return

        retrieval_ms = int((time.perf_counter() - t0) * 1000)
        doc_names_preview = unique_source_documents(citations)

        # Immediately emit retrieved citations & confidence BEFORE LLM starts generating!
        yield {
            "type": "meta",
            "session_id": sid,
            "question": clean_q,
            "rewritten_query": rewritten,
            "source_documents": doc_names_preview,
            "source_document": ", ".join(doc_names_preview),
            "citations": [c.model_dump() for c in citations],
            "confidence": confidence,
            "retrieval_ms": retrieval_ms,
            "warnings": warnings,
            "search_mode": search_mode,
            "selected_document": resolved_doc_name or selected_document,
        }

        context_block = _build_context_block(validated_hits)
        user_payload = (
            f"<DOCUMENT_CONTEXT>\n{context_block}\n</DOCUMENT_CONTEXT>\n\n"
            f"<STUDENT_QUESTION>\n{clean_q}\n</STUDENT_QUESTION>\n\n"
            f"Interpreted search intent: {rewritten}\n"
            "Remember: Answer ONLY from <DOCUMENT_CONTEXT> using the required ANSWER / SOURCE DOCUMENT / SECTION / PAGE format."
        )

        llm_messages = []
        if _needs_rewrite(clean_q, history):
            for msg in history[-2:]:
                content = msg.answer if (msg.role == "assistant" and msg.answer) else msg.content
                llm_messages.append({"role": msg.role, "content": content[:320]})
        llm_messages.append({"role": "user", "content": user_payload})

        accumulated: List[str] = []
        ttft_ms: Optional[int] = None
        try:
            for token in self.llm_client.generate_stream(
                system_prompt=RAG_ANSWER_SYSTEM_PROMPT,
                messages=llm_messages,
            ):
                if ttft_ms is None:
                    ttft_ms = int((time.perf_counter() - t0) * 1000)
                accumulated.append(token)
                yield {"type": "token", "content": token}
        except LLMUnavailableError as exc:
            yield {"type": "error", "detail": str(exc)}
            return

        raw_answer = "".join(accumulated)
        formatted, answer_text, source_str, pdf_page_str, is_unavail = parse_and_enforce_format(
            raw_answer, citations
        )
        if is_unavail:
            citations = []

        doc_names = (
            [d.strip() for d in re.search(r"SOURCE\s*DOCUMENT\s*:\s*(.*?)(?=\n\s*SECTION\s*:|\Z)", formatted, re.I | re.S).group(1).split(",") if d.strip()]
            if (not is_unavail and "SOURCE DOCUMENT:" in formatted)
            else []
        )
        if not doc_names:
            doc_names = unique_source_documents(citations)
        doc_name_str = ", ".join(doc_names)

        self.conversations.add_message(
            sid,
            ChatMessage(
                role="assistant",
                content=formatted,
                answer=answer_text,
                source=source_str,
                source_document=doc_name_str,
                source_documents=doc_names,
                pdf_page=pdf_page_str,
                search_mode=search_mode,
                selected_document=resolved_doc_name or selected_document,
                citations=citations,
                rewritten_query=rewritten,
                confidence=confidence,
                is_grounded=True,
                is_unavailable=is_unavail,
            ),
        )

        yield {
            "type": "done",
            "session_id": sid,
            "question": clean_q,
            "rewritten_query": rewritten,
            "formatted_response": formatted,
            "answer": answer_text,
            "source": source_str,
            "source_document": doc_name_str,
            "source_documents": doc_names,
            "section": source_str,
            "pdf_page": pdf_page_str,
            "search_mode": search_mode,
            "selected_document": resolved_doc_name or selected_document,
            "citations": [c.model_dump() for c in citations],
            "confidence": confidence,
            "is_grounded": True,
            "is_unavailable": is_unavail,
            "llm_provider": str(self.llm_client.provider),
            "llm_model": str(self.llm_client.model),
            "embedding_backend": str(emb_info["backend"]),
            "vector_backend": self.vector_store.backend_name,
            "retrieval_count": len(citations),
            "retrieval_ms": retrieval_ms,
            "ttft_ms": ttft_ms or int((time.perf_counter() - t0) * 1000),
            "latency_ms": int((time.perf_counter() - t0) * 1000),
            "warnings": warnings,
        }
