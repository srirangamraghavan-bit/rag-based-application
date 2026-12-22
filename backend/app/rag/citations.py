"""Citation formatting, strict response parsing, and metadata verification."""
from __future__ import annotations

import re
from typing import List, Tuple

from app.config import UNAVAILABLE_MESSAGE
from app.models.schemas import Citation
from app.vectorstore.store import SearchHit


def hits_to_citations(hits: List[SearchHit]) -> List[Citation]:
    citations: List[Citation] = []
    for hit in hits:
        c = hit.chunk
        # Clean leading [Section ...] bracket tag for display snippet
        snippet = re.sub(r"^\[[^\]]+\](?:\s*\[TABLE\])?\s*", "", c.text).strip()
        if len(snippet) > 420:
            snippet = snippet[:417].rstrip() + "..."
        citations.append(
            Citation(
                chunk_id=c.chunk_id,
                doc_id=c.doc_id,
                doc_name=c.doc_name,
                page_number=c.page_number,
                section_number=c.section_number,
                section_title=c.section_title,
                subsection=c.subsection,
                content_type=c.content_type,
                score=round(hit.combined_score, 3),
                semantic_score=round(hit.semantic_score, 3),
                lexical_score=round(hit.lexical_score, 3),
                snippet=snippet,
                raw_markdown=c.raw_markdown,
            )
        )
    return citations


def unique_source_documents(citations: List[Citation]) -> List[str]:
    return list(dict.fromkeys(c.doc_name for c in citations if c.doc_name))


def build_reference_summary(citations: List[Citation]) -> Tuple[str, str]:
    """Build deterministic SOURCE and PDF PAGE strings from verified retrieved metadata."""
    seen_sections: List[str] = []
    seen_pages: List[int] = []
    for cit in citations:
        if cit.section_number and cit.section_number != "General":
            label = f"Section {cit.section_number} — {cit.section_title}"
        else:
            label = cit.section_title or "Academic Regulations"
        if label not in seen_sections:
            seen_sections.append(label)
        if cit.page_number not in seen_pages:
            seen_pages.append(cit.page_number)
    seen_pages.sort()
    source_str = "; ".join(seen_sections) if seen_sections else "Academic Regulations"
    page_str = ", ".join(str(p) for p in seen_pages) if seen_pages else "N/A"
    return source_str, page_str


def parse_and_enforce_format(
    raw_llm_output: str,
    citations: List[Citation],
) -> Tuple[str, str, str, str, bool]:
    """Parse LLM output and enforce the mandatory ANSWER / SOURCE DOCUMENT / SECTION / PAGE format.

    Returns: (formatted_response, answer, source_section, pdf_page, is_unavailable)
    """
    text = (raw_llm_output or "").strip()

    # Check if the LLM explicitly reported unavailable information (exact or paraphrased refusal)
    tl = text.lower()
    refusal_patterns = (
        UNAVAILABLE_MESSAGE.lower(),
        "not available in the provided academic regulations document",
        "not available in the provided document",
        "provided documents do not contain",
        "provided document does not contain",
        "uploaded documents do not contain",
        "context does not contain",
        "do not contain enough information",
        "does not contain enough information",
        "do not contain information about",
        "does not contain information about",
        "no information about this in the provided",
    )
    if any(p in tl for p in refusal_patterns) and len(tl) < 280:
        return UNAVAILABLE_MESSAGE, UNAVAILABLE_MESSAGE, "None", "N/A", True

    # Extract sections with flexible regex (supports both new and legacy labels)
    ans_match = re.search(
        r"ANSWER\s*:\s*(.*?)(?=\n\s*(?:SOURCE\s*DOCUMENT|SOURCE|SECTION)\s*:|\Z)",
        text,
        re.IGNORECASE | re.DOTALL,
    )
    doc_match = re.search(
        r"SOURCE\s*DOCUMENT\s*:\s*(.*?)(?=\n\s*(?:SECTION|PDF\s*PAGE|PAGE)\s*:|\Z)",
        text,
        re.IGNORECASE | re.DOTALL,
    )
    sec_match = re.search(
        r"(?:SECTION|SOURCE)\s*:\s*(.*?)(?=\n\s*(?:PDF\s*PAGE|PAGE)\s*:|\Z)",
        text,
        re.IGNORECASE | re.DOTALL,
    )
    page_match = re.search(r"(?:PDF\s*PAGE|PAGE)\s*:\s*(.*)$", text, re.IGNORECASE | re.DOTALL)

    answer = ans_match.group(1).strip() if ans_match else text
    default_source, default_pages = build_reference_summary(citations)
    valid_docs = unique_source_documents(citations)
    llm_doc_raw = doc_match.group(1).strip() if doc_match else ""
    verified_docs = [d for d in valid_docs if llm_doc_raw and d.lower() in llm_doc_raw.lower()]
    active_docs = verified_docs if verified_docs else valid_docs
    doc_name = ", ".join(active_docs) if active_docs else "Unavailable"

    # Prefer verified retrieved metadata when LLM omits or outputs placeholder citations
    llm_source = sec_match.group(1).strip() if sec_match else ""
    llm_page = page_match.group(1).strip() if page_match else ""

    raw_source = (
        llm_source
        if (llm_source and "[" not in llm_source and llm_source.lower() != "none")
        else default_source
    )
    # Deduplicate repeated section names while preserving order
    deduped_secs: List[str] = []
    for part in re.split(r"\s*;\s*|\n+", raw_source):
        clean_part = part.strip(" ;,-")
        if clean_part and clean_part.lower() not in {s.lower() for s in deduped_secs}:
            deduped_secs.append(clean_part)
    source = "; ".join(deduped_secs) if deduped_secs else default_source
    # Verify page numbers contain digits and come from retrieved hits
    valid_pages = {str(c.page_number) for c in citations}
    extracted_nums = re.findall(r"\d+", llm_page)
    verified_nums = [n for n in extracted_nums if n in valid_pages]
    if verified_nums:
        pdf_page = ", ".join(str(p) for p in sorted({int(n) for n in verified_nums}))
    else:
        pdf_page = default_pages

    formatted = (
        f"ANSWER:\n{answer}\n\n"
        f"SOURCE DOCUMENT:\n{doc_name}\n\n"
        f"SECTION:\n{source}\n\n"
        f"PAGE:\n{pdf_page}"
    )
    return formatted, answer, source, pdf_page, False
