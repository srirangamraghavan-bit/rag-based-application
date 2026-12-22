"""Structure-aware chunking preserving sections, tables, and page metadata."""
from __future__ import annotations

import re
from typing import List

from app.ingestion.table_extractor import ExtractedTable, _linearize, _to_markdown
from app.ingestion.text_extractor import ExtractedPage
from app.models.schemas import DocumentChunk


def _split_long_text(text: str, chunk_size: int, chunk_overlap: int) -> List[str]:
    text = text.strip()
    if len(text) <= chunk_size:
        return [text] if text else []

    # Try sentence-boundary splitting first
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])", text)
    chunks: List[str] = []
    current = ""

    for sent in sentences:
        if not current:
            current = sent
        elif len(current) + 1 + len(sent) <= chunk_size:
            current = f"{current} {sent}"
        else:
            chunks.append(current.strip())
            # Build overlap from tail of previous chunk
            if chunk_overlap > 0 and len(current) > chunk_overlap:
                overlap_tail = current[-chunk_overlap:]
                # Snap forward to a word boundary
                space_idx = overlap_tail.find(" ")
                if 0 < space_idx < len(overlap_tail) - 10:
                    overlap_tail = overlap_tail[space_idx + 1 :]
                current = f"{overlap_tail} {sent}".strip()
            else:
                current = sent

        # Hard-wrap single overly long sentence/blob
        while len(current) > int(chunk_size * 1.4):
            cut = current.rfind(" ", 0, chunk_size)
            if cut < chunk_size // 2:
                cut = chunk_size
            chunks.append(current[:cut].strip())
            start = max(0, cut - chunk_overlap)
            current = current[start:].strip()

    if current.strip():
        chunks.append(current.strip())
    return chunks


def _context_prefix(section_number: str, section_title: str, subsection: str, page_number: int) -> str:
    sec_label = (
        f"Section {section_number} - {section_title}"
        if section_number and section_number != "General"
        else section_title
    )
    if subsection and subsection.lower() not in sec_label.lower():
        sec_label = f"{sec_label} > {subsection}"
    return f"[{sec_label} | Page {page_number}]"


def build_chunks(
    doc_name: str,
    pages: List[ExtractedPage],
    tables: List[ExtractedTable],
    chunk_size: int = 900,
    chunk_overlap: int = 180,
    doc_id: str = "",
) -> List[DocumentChunk]:
    """Create semantically meaningful chunks from extracted paragraphs and tables."""
    chunks: List[DocumentChunk] = []
    chunk_counter = 0
    id_prefix = f"{doc_id[:12]}_" if doc_id else ""

    def _next_id(prefix: str) -> str:
        nonlocal chunk_counter
        chunk_counter += 1
        return f"{id_prefix}{prefix}_{chunk_counter:05d}"

    # 1. Paragraph & heading-grouped chunks per page & section
    for page in pages:
        groups: List[dict] = []
        for blk in page.blocks:
            key = (blk.section_number, blk.section_title, blk.subsection)
            if not groups or groups[-1]["key"] != key:
                groups.append(
                    {
                        "key": key,
                        "section_number": blk.section_number,
                        "section_title": blk.section_title,
                        "subsection": blk.subsection,
                        "texts": [],
                    }
                )
            groups[-1]["texts"].append(blk.text)

        for grp in groups:
            combined = "\n".join(t.strip() for t in grp["texts"] if t.strip()).strip()
            if len(combined) < 20:
                continue
            prefix = _context_prefix(
                grp["section_number"], grp["section_title"], grp["subsection"], page.page_number
            )
            pieces = _split_long_text(combined, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
            for piece in pieces:
                full_text = f"{prefix}\n{piece}"
                chunks.append(
                    DocumentChunk(
                        chunk_id=_next_id("p"),
                        doc_id=doc_id,
                        doc_name=doc_name,
                        page_number=page.page_number,
                        section_number=grp["section_number"],
                        section_title=grp["section_title"],
                        subsection=grp["subsection"],
                        content_type="paragraph",
                        text=full_text,
                        char_count=len(full_text),
                    )
                )

    # 2. Dedicated table chunks (never ignored; split large tables by row group with repeated headers)
    max_table_rows_per_chunk = 18
    for tbl in tables:
        prefix = _context_prefix(tbl.section_number, tbl.section_title, tbl.subsection, tbl.page_number)
        row_groups = [
            tbl.rows[i : i + max_table_rows_per_chunk]
            for i in range(0, max(1, len(tbl.rows)), max_table_rows_per_chunk)
        ]
        for group_idx, rows_slice in enumerate(row_groups, start=1):
            caption = tbl.caption
            if len(row_groups) > 1:
                caption = f"{caption} (Part {group_idx}/{len(row_groups)})".strip()
            md = _to_markdown(tbl.headers, rows_slice)
            lin = _linearize(tbl.headers, rows_slice, caption=caption)
            full_text = f"{prefix} [TABLE]\n{lin}\n\n{md}"
            chunks.append(
                DocumentChunk(
                    chunk_id=_next_id("t"),
                    doc_id=doc_id,
                    doc_name=doc_name,
                    page_number=tbl.page_number,
                    section_number=tbl.section_number,
                    section_title=tbl.section_title,
                    subsection=tbl.subsection,
                    content_type="table",
                    text=full_text,
                    raw_markdown=md,
                    char_count=len(full_text),
                    table_index=tbl.table_index,
                )
            )

    # Keep chunks ordered by page number, paragraphs before tables on same page
    # Deduplicate any identical chunk text on the same page
    seen_keys: set[tuple[int, str, str]] = set()
    deduped: List[DocumentChunk] = []
    for chunk in sorted(
        chunks, key=lambda c: (c.page_number, 0 if c.content_type == "paragraph" else 1, c.chunk_id)
    ):
        norm = re.sub(r"\s+", " ", chunk.text).strip().lower()
        key = (chunk.page_number, chunk.content_type, norm)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        deduped.append(chunk)
    return deduped
