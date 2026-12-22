"""Complete intent-aware, multi-document Retrieval-Augmented Generation (RAG) orchestrator."""
from __future__ import annotations

import logging
import re
import time
from typing import Dict, List, Optional, Tuple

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
from app.rag.query_analyzer import QueryAnalysis, analyze_query
from app.rag.reranker import rerank_hits
from app.vectorstore.store import HybridVectorStore, SearchHit, tokenize

logger = logging.getLogger(__name__)

_INJECTION_COMPILED = [re.compile(p, re.IGNORECASE) for p in PROMPT_INJECTION_PATTERNS]
_GENERIC_QUERY_WORDS = {
    "what", "why", "when", "where", "who", "how", "explain", "describe", "tell",
    "give", "list", "define", "difference", "between", "compare", "comparison",
    "types", "kinds", "stages", "steps", "lifecycle", "process", "used", "work",
    "works", "working", "mean", "meaning", "example", "examples", "good", "best",
    "need", "needed", "required", "minimum", "maximum", "please", "short", "detail",
}


def _detect_prompt_injection(question: str) -> bool:
    return any(p.search(question) for p in _INJECTION_COMPILED)


def _content_tokens(text: str) -> set[str]:
    return {t for t in tokenize(text) if t not in _GENERIC_QUERY_WORDS and len(t) > 1}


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
            body = re.sub(r"^\[[^\]]+\](?:\s*\[TABLE\])?\s*", "", c.text).strip()
        blocks.append(
            f"[P{idx}|{content_tag}] Doc: {c.doc_name} | Sec: {sec_label} | Page: {c.page_number}\n{body}"
        )
    return "\n\n".join(blocks)


def _format_history_for_rewrite(history: List[ChatMessage]) -> str:
    lines: List[str] = []
    for msg in history[-4:]:
        role = "User" if msg.role == "user" else "Assistant"
        content = msg.answer if (msg.role == "assistant" and msg.answer) else msg.content
        if len(content) > 220:
            content = content[:217] + "..."
        lines.append(f"{role}: {content}")
    return "\n".join(lines)


def _compute_calibrated_confidence(
    analysis: QueryAnalysis,
    hits: List[SearchHit],
    answer_text: Optional[str] = None,
    is_unavailable: bool = False,
) -> float:
    """Multi-factor calibrated confidence (never just raw top cosine similarity!).

    Factors:
    1. Top & average retrieval relevance across validated passages
    2. Coverage of distinctive query concepts in the retrieved evidence
    3. Entity completeness (for comparisons, verifies BOTH entities are covered)
    4. Post-generation evidence agreement (checks answer facts/numbers appear in context)
    """
    if is_unavailable or not hits:
        return 0.0

    top_rel = float(hits[0].combined_score)
    top3 = hits[:3]
    avg_rel = sum(h.combined_score for h in top3) / len(top3)
    rel_factor = 0.65 * top_rel + 0.35 * avg_rel

    combined_ctx = " ".join(h.chunk.text for h in hits).lower()
    ctx_tokens = set(tokenize(combined_ctx))
    q_core = _content_tokens(analysis.normalized_query)
    coverage = (len(q_core & ctx_tokens) / len(q_core)) if q_core else 0.5

    # Entity completeness check for comparison queries
    entity_factor = 1.0
    if analysis.intent == "comparison" and len(analysis.entities) == 2:
        covered = 0
        for ent in analysis.entities:
            et = _content_tokens(ent) or set(tokenize(ent))
            if et and (len(et & ctx_tokens) / len(et)) >= 0.5:
                covered += 1
        entity_factor = 0.55 if covered == 1 else (0.25 if covered == 0 else 1.0)

    # Pre-generation calibrated score
    pre_score = (0.48 * rel_factor + 0.36 * coverage + 0.16 * min(1.0, hits[0].semantic_score)) * entity_factor

    if not answer_text:
        return round(float(min(0.96, max(0.05, pre_score))), 3)

    # Post-generation agreement: verify numbers & key answer tokens exist in retrieved context
    ans_nums = set(re.findall(r"\b\d+(?:\.\d+)?%?\b", answer_text))
    if ans_nums:
        # Exclude tiny structural numbering (1..6) that could be bullet list numbers
        check_nums = {n for n in ans_nums if not (n.isdigit() and 1 <= int(n) <= 8)}
        num_agree = (sum(1 for n in check_nums if n in combined_ctx) / len(check_nums)) if check_nums else 1.0
    else:
        num_agree = 1.0

    ans_tokens = _content_tokens(answer_text)
    tok_agree = (len(ans_tokens & ctx_tokens) / len(ans_tokens)) if ans_tokens else 0.7
    agreement = 0.55 * tok_agree + 0.45 * num_agree

    final_score = 0.72 * pre_score + 0.28 * agreement
    return round(float(min(0.97, max(0.08, final_score))), 3)


def _extract_doc_names(formatted: str, citations, is_unavail: bool) -> List[str]:
    if is_unavail:
        return []
    m = re.search(r"SOURCE\s*DOCUMENT\s*:\s*(.*?)(?=\n\s*SECTION\s*:|\Z)", formatted, re.I | re.S)
    if m:
        parsed = [d.strip() for d in m.group(1).split(",") if d.strip()]
        if parsed:
            return parsed
    return unique_source_documents(citations)


def _build_user_payload(clean_q: str, analysis: QueryAnalysis, context_block: str) -> str:
    entity_line = (
        f"Key entities to address: {', '.join(analysis.entities)}\n"
        if analysis.entities
        else ""
    )
    return (
        f"<DOCUMENT_CONTEXT>\n{context_block}\n</DOCUMENT_CONTEXT>\n\n"
        f"<STUDENT_QUESTION>\n{clean_q}\n</STUDENT_QUESTION>\n\n"
        f"Question analysis:\n"
        f"- Interpreted query: {analysis.normalized_query}\n"
        f"- Detected intent: {analysis.intent}\n"
        f"- Expected answer format: {analysis.expected_answer_type}\n"
        f"{entity_line}"
        f"- Style rule: {analysis.style_guidance}\n\n"
        "Answer ONLY from <DOCUMENT_CONTEXT> using the mandatory ANSWER / SOURCE DOCUMENT / SECTION / PAGE format."
    )


class RAGPipeline:
    """Implements an intelligent, intent-aware, strictly grounded multi-document RAG pipeline."""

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

    def _rewrite_followup(
        self,
        question: str,
        history: List[ChatMessage],
        analysis: QueryAnalysis,
        warnings: List[str],
    ) -> QueryAnalysis:
        """Invoke LLM query rewriting ONLY for genuine contextual follow-ups, then re-analyze intent."""
        if not analysis.needs_llm_rewrite:
            return analysis

        llm_info = self.llm_client.info()
        if not llm_info["configured"]:
            last_user = next((m.content for m in reversed(history) if m.role == "user"), "")
            merged = f"{last_user} {question}".strip() if last_user else question
            return analyze_query(merged, has_history=False)

        try:
            history_str = _format_history_for_rewrite(history)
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
                re_analyzed = analyze_query(clean, has_history=False)
                # Preserve original question string for auditability
                re_analyzed.original_query = question
                re_analyzed.needs_llm_rewrite = True
                return re_analyzed
        except Exception as exc:
            logger.info("Query rewrite skipped due to LLM error: %s", exc)
            warnings.append("Query rewriting fell back to original phrasing.")
        return analysis

    def _resolve_allowed_doc_ids(
        self,
        search_mode: str,
        selected_document: Optional[str],
        document_ids: Optional[List[str]],
    ) -> Tuple[Optional[List[str]], Optional[str]]:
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
            resolved = [d for d in (self.vector_store.resolve_doc_id(x) for x in document_ids) if d]
            return list(dict.fromkeys(resolved)), None

        return None, None

    def _retrieve_multi_query(
        self,
        analysis: QueryAnalysis,
        top_k: int,
        allowed_doc_ids: Optional[List[str]],
    ) -> List[SearchHit]:
        """Multi-query hybrid retrieval fusion across normalized, expanded & sub-queries."""
        queries_to_run: List[str] = []
        seen_q: set[str] = set()
        for q in [analysis.expanded_query] + analysis.sub_queries:
            ql = (q or "").strip().lower()
            if ql and ql not in seen_q:
                queries_to_run.append(q.strip())
                seen_q.add(ql)
        # Cap sub-queries at 3 for crisp speed
        queries_to_run = queries_to_run[:3]

        best_by_id: Dict[str, SearchHit] = {}
        for idx, q in enumerate(queries_to_run):
            hits = self.vector_store.search(
                query=q,
                top_k=top_k if idx == 0 else max(3, top_k - 1),
                hybrid_alpha=self.settings.hybrid_alpha,
                candidate_multiplier=3 if idx == 0 else 2,
                allowed_doc_ids=allowed_doc_ids,
            )
            # Slight discount on auxiliary sub-queries so primary intent stays dominant
            weight = 1.0 if idx == 0 else 0.96
            for h in hits:
                score = h.combined_score * weight
                prev = best_by_id.get(h.chunk.chunk_id)
                if prev is None or score > prev.combined_score:
                    best_by_id[h.chunk.chunk_id] = SearchHit(
                        chunk=h.chunk,
                        combined_score=float(score),
                        semantic_score=h.semantic_score,
                        lexical_score=h.lexical_score,
                    )

        return sorted(best_by_id.values(), key=lambda x: x.combined_score, reverse=True)

    def _validate_context(
        self,
        analysis: QueryAnalysis,
        hits: List[SearchHit],
        threshold: float,
    ) -> Tuple[List[SearchHit], float]:
        """Strict grounding gate: rejects off-topic queries without hallucinating or burning LLM time."""
        if not hits:
            return [], 0.0

        eff_threshold = threshold if self.vector_store.embedding_engine.is_neural else min(threshold, 0.16)
        filtered = [h for h in hits if h.combined_score >= eff_threshold]
        if not filtered:
            return [], 0.0

        best = filtered[0]
        if best.semantic_score < 0.08 and best.lexical_score < 0.12:
            return [], 0.0

        # Check distinctive core query terms (prevents off-topic questions matching generic words like "what")
        q_core = _content_tokens(analysis.normalized_query)
        if q_core:
            top_text_toks = set(tokenize(" ".join(h.chunk.text for h in filtered[:4])))
            overlap_count = len(q_core & top_text_toks)
            overlap_ratio = overlap_count / len(q_core)

            if self.vector_store.embedding_engine.is_neural:
                # Zero core-concept overlap requires very strong dense similarity (true paraphrase)
                if overlap_count == 0 and best.semantic_score < 0.64:
                    return [], 0.0
                # Very low lexical overlap AND modest dense similarity -> off-topic!
                if overlap_ratio < 0.25 and best.semantic_score < 0.58:
                    return [], 0.0
            else:
                if overlap_count == 0:
                    return [], 0.0

        pre_conf = _compute_calibrated_confidence(analysis, filtered)
        return filtered, pre_conf

    def _prepare_rag(
        self,
        clean_q: str,
        sid: str,
        history: List[ChatMessage],
        search_mode: str,
        selected_document: Optional[str],
        document_ids: Optional[List[str]],
        top_k: int,
        threshold: float,
        use_rerank: bool,
        warnings: List[str],
    ):
        if _detect_prompt_injection(clean_q):
            warnings.append("Potential prompt-injection phrasing detected; enforced strict document-only policy.")

        initial_analysis = analyze_query(clean_q, has_history=bool(history))
        analysis = self._rewrite_followup(clean_q, history, initial_analysis, warnings)

        # Give complex intents (comparison / lifecycle / list) slightly richer context without bloating simple Qs
        eff_top_k = max(top_k, 6) if analysis.intent in {"comparison", "lifecycle_process"} else top_k

        allowed_doc_ids, resolved_doc_name = self._resolve_allowed_doc_ids(
            search_mode=search_mode,
            selected_document=selected_document,
            document_ids=document_ids,
        )
        if allowed_doc_ids is not None and len(allowed_doc_ids) == 0:
            return analysis, [], [], 0.0, resolved_doc_name, "missing_scope"

        raw_hits = self._retrieve_multi_query(analysis, top_k=eff_top_k, allowed_doc_ids=allowed_doc_ids)
        ranked_hits = (
            rerank_hits(analysis.normalized_query, raw_hits, top_k=eff_top_k, analysis=analysis)
            if use_rerank
            else raw_hits[:eff_top_k]
        )
        validated_hits, pre_conf = self._validate_context(analysis, ranked_hits, threshold=threshold)
        return analysis, validated_hits, hits_to_citations(validated_hits), pre_conf, resolved_doc_name, "ok"

    def _build_llm_messages(
        self,
        clean_q: str,
        analysis: QueryAnalysis,
        validated_hits: List[SearchHit],
        history: List[ChatMessage],
    ) -> List[Dict[str, str]]:
        context_block = _build_context_block(validated_hits)
        user_payload = _build_user_payload(clean_q, analysis, context_block)
        msgs: List[Dict[str, str]] = []
        if analysis.needs_llm_rewrite and history:
            for msg in history[-2:]:
                content = msg.answer if (msg.role == "assistant" and msg.answer) else msg.content
                msgs.append({"role": msg.role, "content": content[:280]})
        msgs.append({"role": "user", "content": user_payload})
        return msgs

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

        self.conversations.add_message(sid, ChatMessage(role="user", content=clean_q))
        llm_info = self.llm_client.info()
        emb_info = self.vector_store.embedding_engine.info()

        if not self.vector_store.is_ready:
            msg = "The knowledge base is empty. Please upload and index a PDF document in the Admin Dashboard first."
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

        analysis, validated_hits, citations, pre_conf, resolved_doc_name, scope_status = self._prepare_rag(
            clean_q, sid, history, search_mode, selected_document, document_ids, k, threshold, use_rerank, warnings
        )

        if scope_status == "missing_scope":
            msg = (
                f"The selected document '{selected_document or ''}' is not indexed in the knowledge base."
                if search_mode == "selected"
                else "No matching indexed documents were selected."
            )
            self.conversations.add_message(
                sid, ChatMessage(role="assistant", content=msg, answer=msg, is_grounded=False, is_unavailable=True)
            )
            return ChatResponse(
                session_id=sid, question=clean_q, rewritten_query=analysis.normalized_query,
                formatted_response=msg, answer=msg, source="None", pdf_page="N/A",
                search_mode=search_mode, selected_document=selected_document, confidence=0.0,
                is_grounded=False, is_unavailable=True, llm_provider=str(llm_info["provider"]),
                llm_model=str(llm_info["model"]), embedding_backend=str(emb_info["backend"]),
                vector_backend=self.vector_store.backend_name, latency_ms=int((time.perf_counter() - t0) * 1000),
            )

        if not validated_hits:
            self.conversations.add_message(
                sid,
                ChatMessage(
                    role="assistant", content=UNAVAILABLE_MESSAGE, answer=UNAVAILABLE_MESSAGE,
                    source="None", pdf_page="N/A", citations=[], rewritten_query=analysis.normalized_query,
                    confidence=0.0, is_grounded=True, is_unavailable=True,
                ),
            )
            return ChatResponse(
                session_id=sid, question=clean_q, rewritten_query=analysis.normalized_query,
                formatted_response=UNAVAILABLE_MESSAGE, answer=UNAVAILABLE_MESSAGE,
                source="None", pdf_page="N/A", search_mode=search_mode,
                selected_document=resolved_doc_name or selected_document, citations=[],
                confidence=0.0, is_grounded=True, is_unavailable=True,
                llm_provider=str(llm_info["provider"]), llm_model=str(llm_info["model"]),
                embedding_backend=str(emb_info["backend"]), vector_backend=self.vector_store.backend_name,
                retrieval_count=0, latency_ms=int((time.perf_counter() - t0) * 1000), warnings=warnings,
            )

        llm_messages = self._build_llm_messages(clean_q, analysis, validated_hits, history)
        try:
            raw_answer = self.llm_client.generate(
                system_prompt=RAG_ANSWER_SYSTEM_PROMPT,
                messages=llm_messages,
            )
        except LLMUnavailableError as exc:
            raise RuntimeError(str(exc)) from exc

        formatted, answer_text, source_str, pdf_page_str, is_unavail = parse_and_enforce_format(
            raw_answer, citations
        )
        if is_unavail:
            citations = []
        final_conf = _compute_calibrated_confidence(
            analysis, validated_hits, answer_text=answer_text, is_unavailable=is_unavail
        )
        doc_names = _extract_doc_names(formatted, citations, is_unavail)
        doc_name_str = ", ".join(doc_names)

        self.conversations.add_message(
            sid,
            ChatMessage(
                role="assistant", content=formatted, answer=answer_text, source=source_str,
                source_document=doc_name_str, source_documents=doc_names, pdf_page=pdf_page_str,
                search_mode=search_mode, selected_document=resolved_doc_name or selected_document,
                citations=citations, rewritten_query=analysis.normalized_query,
                confidence=final_conf, is_grounded=True, is_unavailable=is_unavail,
            ),
        )

        return ChatResponse(
            session_id=sid, question=clean_q, rewritten_query=analysis.normalized_query,
            formatted_response=formatted, answer=answer_text, source=source_str,
            source_document=doc_name_str, source_documents=doc_names, section=source_str,
            pdf_page=pdf_page_str, search_mode=search_mode,
            selected_document=resolved_doc_name or selected_document, citations=citations,
            confidence=final_conf, is_grounded=True, is_unavailable=is_unavail,
            llm_provider=str(self.llm_client.provider), llm_model=str(self.llm_client.model),
            embedding_backend=str(emb_info["backend"]), vector_backend=self.vector_store.backend_name,
            retrieval_count=len(citations), latency_ms=int((time.perf_counter() - t0) * 1000),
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
        """Stream intent-aware RAG events (meta -> token* -> done) for instant perceived speed."""
        t0 = time.perf_counter()
        warnings: List[str] = []
        clean_q = re.sub(r"\s+", " ", question).strip()

        sid = self.conversations.get_or_create_session(session_id)
        history = self.conversations.get_recent_window(sid)
        k = top_k or self.settings.top_k
        threshold = self.settings.similarity_threshold if similarity_threshold is None else similarity_threshold
        use_rerank = self.settings.rerank_enabled if rerank_enabled is None else rerank_enabled

        self.conversations.add_message(sid, ChatMessage(role="user", content=clean_q))
        emb_info = self.vector_store.embedding_engine.info()

        def _emit_unavailable(msg: str, is_grounded: bool = True, rewritten_q: str = clean_q):
            self.conversations.add_message(
                sid,
                ChatMessage(
                    role="assistant", content=msg, answer=msg, source="None", pdf_page="N/A",
                    citations=[], rewritten_query=rewritten_q, confidence=0.0,
                    is_grounded=is_grounded, is_unavailable=True,
                ),
            )
            return {
                "type": "done", "session_id": sid, "question": clean_q, "rewritten_query": rewritten_q,
                "formatted_response": msg, "answer": msg, "source": "None", "source_document": "",
                "source_documents": [], "section": "None", "pdf_page": "N/A",
                "search_mode": search_mode, "selected_document": selected_document, "citations": [],
                "confidence": 0.0, "is_grounded": is_grounded, "is_unavailable": True,
                "latency_ms": int((time.perf_counter() - t0) * 1000),
                "ttft_ms": int((time.perf_counter() - t0) * 1000), "warnings": warnings,
            }

        if not self.vector_store.is_ready:
            yield _emit_unavailable(
                "The knowledge base is empty. Please upload and index a PDF document in the Admin Dashboard first.",
                is_grounded=False,
            )
            return

        analysis, validated_hits, citations, pre_conf, resolved_doc_name, scope_status = self._prepare_rag(
            clean_q, sid, history, search_mode, selected_document, document_ids, k, threshold, use_rerank, warnings
        )

        if scope_status == "missing_scope":
            yield _emit_unavailable(
                f"The selected document '{selected_document or ''}' is not indexed in the knowledge base."
                if search_mode == "selected"
                else "No matching indexed documents were selected.",
                is_grounded=False,
                rewritten_q=analysis.normalized_query,
            )
            return

        if not validated_hits:
            yield _emit_unavailable(UNAVAILABLE_MESSAGE, is_grounded=True, rewritten_q=analysis.normalized_query)
            return

        retrieval_ms = int((time.perf_counter() - t0) * 1000)
        doc_names_preview = unique_source_documents(citations)
        yield {
            "type": "meta",
            "session_id": sid,
            "question": clean_q,
            "rewritten_query": analysis.normalized_query,
            "intent": analysis.intent,
            "source_documents": doc_names_preview,
            "source_document": ", ".join(doc_names_preview),
            "citations": [c.model_dump() for c in citations],
            "confidence": pre_conf,
            "retrieval_ms": retrieval_ms,
            "warnings": warnings,
            "search_mode": search_mode,
            "selected_document": resolved_doc_name or selected_document,
        }

        llm_messages = self._build_llm_messages(clean_q, analysis, validated_hits, history)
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
        final_conf = _compute_calibrated_confidence(
            analysis, validated_hits, answer_text=answer_text, is_unavailable=is_unavail
        )
        doc_names = _extract_doc_names(formatted, citations, is_unavail)
        doc_name_str = ", ".join(doc_names)

        self.conversations.add_message(
            sid,
            ChatMessage(
                role="assistant", content=formatted, answer=answer_text, source=source_str,
                source_document=doc_name_str, source_documents=doc_names, pdf_page=pdf_page_str,
                search_mode=search_mode, selected_document=resolved_doc_name or selected_document,
                citations=citations, rewritten_query=analysis.normalized_query,
                confidence=final_conf, is_grounded=True, is_unavailable=is_unavail,
            ),
        )

        yield {
            "type": "done", "session_id": sid, "question": clean_q,
            "rewritten_query": analysis.normalized_query, "intent": analysis.intent,
            "formatted_response": formatted, "answer": answer_text, "source": source_str,
            "source_document": doc_name_str, "source_documents": doc_names,
            "section": source_str, "pdf_page": pdf_page_str, "search_mode": search_mode,
            "selected_document": resolved_doc_name or selected_document,
            "citations": [c.model_dump() for c in citations], "confidence": final_conf,
            "is_grounded": True, "is_unavailable": is_unavail,
            "llm_provider": str(self.llm_client.provider), "llm_model": str(self.llm_client.model),
            "embedding_backend": str(emb_info["backend"]), "vector_backend": self.vector_store.backend_name,
            "retrieval_count": len(citations), "retrieval_ms": retrieval_ms,
            "ttft_ms": ttft_ms or int((time.perf_counter() - t0) * 1000),
            "latency_ms": int((time.perf_counter() - t0) * 1000), "warnings": warnings,
        }
