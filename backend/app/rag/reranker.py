"""Intent-aware, entity-balanced, deduplicating reranker for multi-domain RAG retrieval."""
from __future__ import annotations

import re
from typing import List, Optional, Set

from app.rag.query_analyzer import QueryAnalysis
from app.vectorstore.store import SearchHit, tokenize

# Intent-specific evidence cues (domain-neutral)
_INTENT_CUES = {
    "lifecycle_process": {
        "stage", "stages", "phase", "phases", "step", "steps", "lifecycle", "pipeline",
        "workflow", "process", "first", "second", "third", "finally", "then", "next",
        "training", "evaluation", "deployment", "preprocessing", "inference", "architecture",
    },
    "why_reason": {
        "because", "therefore", "purpose", "reason", "prevents", "prevent", "reduces", "reduce",
        "improves", "improve", "helps", "help", "overfitting", "generalization", "variance",
        "benefit", "advantage", "avoids", "avoid", "designed", "allows", "ensures", "order",
    },
    "how_mechanism": {
        "computed", "calculated", "algorithm", "procedure", "step", "steps", "formula",
        "gradient", "derivative", "updates", "update", "using", "method", "mechanism", "process",
    },
    "list_types": {
        "types", "categories", "methods", "techniques", "approaches", "include", "includes",
        "including", "such", "examples", "variants", "classes", "penalty", "dropout", "norm",
    },
    "table_lookup": {
        "table", "grade", "grades", "point", "points", "marks", "range", "scale",
        "percentage", "slab", "criteria", "fee", "credit", "credits", "weightage", "score",
    },
}


def _jaccard_overlap(tokens_a: Set[str], tokens_b: Set[str]) -> float:
    if not tokens_a or not tokens_b:
        return 0.0
    inter = len(tokens_a & tokens_b)
    if inter == 0:
        return 0.0
    return inter / float(len(tokens_a | tokens_b))


def _deduplicate_hits(ordered: List[SearchHit], top_k: int) -> List[SearchHit]:
    """Keep top-ranked diverse passages; drop near-duplicate overlapping chunks from same doc/page."""
    selected: List[SearchHit] = []
    selected_tokens: List[tuple[str, int, Set[str]]] = []

    for hit in ordered:
        c = hit.chunk
        # Strip leading [Section | Page] header before checking body duplication
        body = re.sub(r"^\[[^\]]+\](?:\s*\[TABLE\])?\s*", "", c.text).strip()
        toks = set(tokenize(body))

        is_dup = False
        for prev_doc, prev_page, prev_toks in selected_tokens:
            if c.doc_name == prev_doc and abs(c.page_number - prev_page) <= 1:
                if _jaccard_overlap(toks, prev_toks) >= 0.72:
                    is_dup = True
                    break
        if is_dup:
            continue

        selected.append(hit)
        selected_tokens.append((c.doc_name, c.page_number, toks))
        if len(selected) >= top_k:
            break
    return selected


def rerank_hits(
    query: str,
    hits: List[SearchHit],
    top_k: int = 5,
    analysis: Optional[QueryAnalysis] = None,
) -> List[SearchHit]:
    """Score hits by semantic relevance, exact coverage, section heading, intent cues & entity balance."""
    if not hits:
        return []

    intent = analysis.intent if analysis else "definition"
    entities = analysis.entities if analysis else []
    q_lower = (analysis.normalized_query if analysis else query).lower()
    q_tokens = set(tokenize(q_lower))
    intent_cues = _INTENT_CUES.get(intent, set())
    q_nums = set(re.findall(r"\b\d+(?:\.\d+)?%?\b", q_lower))

    rescored: List[SearchHit] = []
    for hit in hits:
        c = hit.chunk
        header_text = f"{c.section_number} {c.section_title} {c.subsection}".lower()
        header_tokens = set(tokenize(header_text))
        body_lower = c.text.lower()
        body_tokens = set(tokenize(body_lower))

        # 1. Exact query concept coverage
        coverage = (len(q_tokens & body_tokens) / len(q_tokens)) if q_tokens else 0.0
        # 2. Section heading match
        heading_overlap = (len(q_tokens & header_tokens) / max(1, len(q_tokens))) if q_tokens else 0.0
        # 3. Intent cue alignment (gentle boost for passages that actually explain stages/reasons/steps/types)
        cue_hits = len(intent_cues & body_tokens) if intent_cues else 0
        cue_boost = min(0.09, 0.025 * cue_hits)
        # 4. Table boost when query expects structured tabular values
        table_boost = 0.10 if (intent == "table_lookup" and c.content_type == "table") else 0.0
        # 5. Numeric exact match boost
        num_boost = (0.07 * sum(1 for n in q_nums if n in body_lower) / len(q_nums)) if q_nums else 0.0
        # 6. Penalize bare table-of-contents / index lines that only list page dots without explanations
        toc_penalty = 0.12 if (body_lower.count("...") >= 3 or (len(body_lower) < 110 and "contents" in header_text)) else 0.0

        # 7. Exact entity match bonus for comparison questions
        entity_boost = 0.0
        if intent == "comparison" and entities:
            for ent in entities:
                ent_toks = set(tokenize(ent))
                if ent_toks and (len(ent_toks & body_tokens) / len(ent_toks)) >= 0.75:
                    entity_boost += 0.06

        final_score = (
            0.60 * hit.combined_score
            + 0.18 * coverage
            + 0.14 * heading_overlap
            + cue_boost
            + table_boost
            + num_boost
            + entity_boost
            - toc_penalty
        )
        rescored.append(
            SearchHit(
                chunk=c,
                combined_score=float(min(1.0, max(0.0, final_score))),
                semantic_score=hit.semantic_score,
                lexical_score=hit.lexical_score,
            )
        )

    rescored.sort(key=lambda h: h.combined_score, reverse=True)

    # For comparison queries, reserve balanced slots so BOTH compared entities get strong evidence!
    if intent == "comparison" and len(entities) == 2 and top_k >= 2:
        e1_toks = set(tokenize(entities[0]))
        e2_toks = set(tokenize(entities[1]))
        e1_hits = [h for h in rescored if e1_toks and len(e1_toks & set(tokenize(h.chunk.text))) >= max(1, len(e1_toks) // 2)]
        e2_hits = [h for h in rescored if e2_toks and len(e2_toks & set(tokenize(h.chunk.text))) >= max(1, len(e2_toks) // 2)]

        interleaved: List[SearchHit] = []
        seen_ids: Set[str] = set()
        for pair in zip(e1_hits[:2], e2_hits[:2]):
            for h in pair:
                if h.chunk.chunk_id not in seen_ids:
                    interleaved.append(h)
                    seen_ids.add(h.chunk.chunk_id)
        for h in rescored:
            if h.chunk.chunk_id not in seen_ids:
                interleaved.append(h)
                seen_ids.add(h.chunk.chunk_id)
        return _deduplicate_hits(interleaved, top_k=top_k)

    return _deduplicate_hits(rescored, top_k=top_k)
