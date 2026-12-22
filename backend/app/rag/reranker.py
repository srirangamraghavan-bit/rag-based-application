"""Metadata-aware and table-aware reranker for academic regulation retrieval."""
from __future__ import annotations

import re
from typing import List

from app.vectorstore.store import SearchHit, tokenize

TABLE_INTENT_KEYWORDS = {
    "grade", "grades", "grading", "point", "points", "marks", "range", "scale",
    "percentage", "table", "slab", "criteria", "fee", "fees", "credit", "credits",
    "weightage", "distribution", "minimum", "maximum", "cutoff", "letter", "cgpa", "sgpa",
    "division", "class", "distinction", "schedule", "component", "components", "evaluation",
}


def rerank_hits(query: str, hits: List[SearchHit], top_k: int = 6) -> List[SearchHit]:
    """Boost hits whose section titles, exact tokens, or table format strongly match the query."""
    if not hits:
        return []

    q_lower = query.lower()
    q_tokens = set(tokenize(query))
    has_table_intent = bool(q_tokens & TABLE_INTENT_KEYWORDS) or any(
        kw in q_lower for kw in ("how many marks", "what grade", "score range", "pass mark", "credit structure")
    )

    rescored: List[SearchHit] = []
    for hit in hits:
        chunk = hit.chunk
        header_text = f"{chunk.section_number} {chunk.section_title} {chunk.subsection}".lower()
        header_tokens = set(tokenize(header_text))
        body_tokens = set(tokenize(chunk.text))

        # 1. Exact query keyword coverage
        coverage = (len(q_tokens & body_tokens) / len(q_tokens)) if q_tokens else 0.0
        # 2. Section heading alignment (strong precision signal in regulation PDFs)
        heading_overlap = (len(q_tokens & header_tokens) / max(1, len(q_tokens))) if q_tokens else 0.0
        # 3. Table relevance boost when student asks for structured values/grades/scales
        table_boost = 0.08 if (has_table_intent and chunk.content_type == "table") else 0.0
        # 4. Numerical match boost (e.g., "75%", "40", "5.0")
        q_nums = set(re.findall(r"\b\d+(?:\.\d+)?%?\b", q_lower))
        num_boost = 0.0
        if q_nums:
            chunk_lower = chunk.text.lower()
            matched = sum(1 for num in q_nums if num in chunk_lower)
            num_boost = 0.07 * (matched / len(q_nums))

        final_score = (
            0.70 * hit.combined_score
            + 0.16 * coverage
            + 0.14 * heading_overlap
            + table_boost
            + num_boost
        )
        rescored.append(
            SearchHit(
                chunk=chunk,
                combined_score=float(min(1.0, max(0.0, final_score))),
                semantic_score=hit.semantic_score,
                lexical_score=hit.lexical_score,
            )
        )

    rescored.sort(key=lambda h: h.combined_score, reverse=True)
    return rescored[:top_k]
