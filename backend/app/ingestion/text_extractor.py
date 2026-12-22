"""Structure-aware PDF text extraction preserving headings, section numbers, and page numbers."""
from __future__ import annotations

import re
import statistics
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pymupdf as fitz  # PyMuPDF

from app.ingestion.table_extractor import ExtractedTable

# Regexes for university academic regulation numbering patterns
SECTION_PATTERNS = [
    re.compile(
        r"^(?:SECTION|PART|CHAPTER|ARTICLE|REGULATION)\s+([IVXLC]+|\d+(?:\.\d+)*)\s*[:.\-–—]?\s*(.+)?$",
        re.IGNORECASE,
    ),
    re.compile(r"^(\d+(?:\.\d+){0,3})\s*[.)\-–—:]?\s+([A-Z][A-Za-z0-9 &,/()'\"\-]{2,95})$"),
    re.compile(r"^(\d+(?:\.\d+){1,3})\s+([A-Za-z].{2,95})$"),
    re.compile(r"^([A-Z]\.\d+(?:\.\d+)*)\s*[:.\-–—]?\s+(.{2,95})$"),
]

SUBSECTION_PATTERNS = [
    re.compile(r"^(\([a-z0-9]+\))\s+([A-Z].{2,90})$"),
    re.compile(r"^([a-z])\)\s+([A-Z].{2,90})$"),
]

STANDALONE_PAGE_NUM = re.compile(r"^(?:page\s*)?\d+\s*(?:of\s*\d+)?$", re.IGNORECASE)


@dataclass
class TextBlock:
    page_number: int
    y0: float
    text: str
    section_number: str
    section_title: str
    subsection: str
    is_heading: bool = False


@dataclass
class ExtractedPage:
    page_number: int
    blocks: List[TextBlock] = field(default_factory=list)
    full_text: str = ""
    sections_on_page: List[str] = field(default_factory=list)


def _overlaps(box_a: Tuple[float, float, float, float], box_b: Tuple[float, float, float, float], tol: float = 4.0) -> bool:
    ax0, ay0, ax1, ay1 = box_a
    bx0, by0, bx1, by1 = box_b
    return not (ax1 < bx0 + tol or ax0 > bx1 - tol or ay1 < by0 + tol or ay0 > by1 - tol)


def _parse_section_header(line: str) -> Optional[Tuple[str, str]]:
    clean = re.sub(r"\s+", " ", line).strip()
    if len(clean) < 3 or len(clean) > 125:
        return None
    # Skip sentences that look like normal prose with numbers/dates
    if clean.endswith(".") and len(clean.split()) > 12:
        return None
    # Skip pure percentage / mark lines
    if re.match(r"^\d+\s*%", clean):
        return None

    for pat in SECTION_PATTERNS:
        m = pat.match(clean)
        if m:
            num = m.group(1).strip()
            title = (m.group(2) or "").strip(" :.-–—")
            # Avoid false matches on years like "2024 University Handbook"
            if re.match(r"^(19|20)\d{2}$", num):
                continue
            if title:
                # Reject if title looks like a full sentence with many lowercase clauses
                if len(title) > 95:
                    continue
                return num, title
            return num, f"Section {num}"
    return None


def _is_visual_heading(text: str, avg_font: float, body_font: float, is_bold: bool) -> bool:
    clean = text.strip()
    if len(clean) < 3 or len(clean) > 110:
        return False
    if clean.endswith(".") and len(clean.split()) > 8:
        return False
    if avg_font >= body_font + 1.4:
        return True
    if is_bold and len(clean.split()) <= 10 and (clean.isupper() or clean[0].isupper()):
        return True
    if clean.isupper() and 4 <= len(clean) <= 65 and any(c.isalpha() for c in clean):
        return True
    return False


def _detect_repeated_headers_footers(doc: fitz.Document) -> set[str]:
    """Identify boilerplate headers/footers repeated across many pages."""
    if len(doc) < 4:
        return set()
    counter: Counter[str] = Counter()
    for page in doc:
        h = page.rect.height
        seen_on_page: set[str] = set()
        for block in page.get_text("blocks"):
            x0, y0, x1, y1, text, *_ = block
            if y0 < h * 0.10 or y1 > h * 0.90:
                norm = re.sub(r"\d+", "#", re.sub(r"\s+", " ", text).strip().lower())
                if 3 <= len(norm) <= 120:
                    seen_on_page.add(norm)
        for item in seen_on_page:
            counter[item] += 1
    threshold = max(3, int(len(doc) * 0.45))
    return {k for k, v in counter.items() if v >= threshold}


def _estimate_body_font_stats(doc: fitz.Document) -> Tuple[float, str]:
    sizes: List[float] = []
    fonts: List[str] = []
    for page in doc:
        d = page.get_text("dict")
        for block in d.get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    txt = span.get("text", "").strip()
                    if len(txt) >= 3:
                        sizes.append(round(float(span.get("size", 10.0)), 1))
                        fonts.append(str(span.get("font", "")).split("+")[-1].lower())
    body_size = 10.0
    if sizes:
        try:
            body_size = float(statistics.mode(sizes))
        except statistics.StatisticsError:
            body_size = float(statistics.median(sizes))
    body_font_family = ""
    if fonts:
        # Normalize base family (e.g., "times-roman" / "times-bold" -> "times")
        families = [f.split("-")[0] for f in fonts if f]
        try:
            body_font_family = statistics.mode(families)
        except statistics.StatisticsError:
            body_font_family = Counter(families).most_common(1)[0][0]
    return body_size, body_font_family


def _is_distinct_font_heading(text: str, font_name: str, body_font_family: str, avg_font: float) -> bool:
    """Detect section headings styled with a distinct display/sans font (common in university handbooks)."""
    if not font_name or not body_font_family:
        return False
    clean = re.sub(r"\s+", " ", text).strip()
    if len(clean) < 3 or len(clean) > 85:
        return False
    if avg_font < 8.4:
        return False
    # Reject table cells, prose fragments ending in period, pure numbers/codes, or lowercase starts
    if clean.endswith(".") or clean[0].islower() or re.match(r"^(?:PO|PSO|PEO)?\d+$", clean, re.I):
        return False
    if re.search(r"\(WK\d", clean, re.I):
        return False
    if not any(c.isalpha() for c in clean):
        return False
    fam = font_name.split("+")[-1].lower().split("-")[0]
    if fam == body_font_family or fam in {"symbol", "zapfdingbats"}:
        return False
    # Ensure it looks like a real heading (title/uppercase, short word count)
    if len(clean.split()) > 10:
        return False
    return True


def extract_text_and_assign_sections(
    pdf_path: Path,
    tables: Optional[List[ExtractedTable]] = None,
) -> Tuple[List[ExtractedPage], int]:
    """Extract ordered text blocks across every page and assign section metadata to both text and tables."""
    tables_by_page: Dict[int, List[ExtractedTable]] = {}
    for tbl in tables or []:
        tables_by_page.setdefault(tbl.page_number, []).append(tbl)

    pages_out: List[ExtractedPage] = []
    current_sec_num = "General"
    current_sec_title = "Academic Regulations"
    current_subsec = ""

    with fitz.open(str(pdf_path)) as doc:
        total_pages = len(doc)
        repeated = _detect_repeated_headers_footers(doc)
        body_font, body_font_family = _estimate_body_font_stats(doc)

        for page_idx, page in enumerate(doc):
            page_num = page_idx + 1
            page_h = page.rect.height
            page_tables = tables_by_page.get(page_num, [])
            page_blocks: List[TextBlock] = []
            page_sections_seen: List[str] = []

            # Sort tables vertically to assign section labels accurately as we walk down the page
            sorted_tables = sorted(page_tables, key=lambda t: t.bbox[1])
            table_bboxes = [t.bbox for t in sorted_tables]
            assigned_tables: set[int] = set()

            raw_dict = page.get_text("dict")
            text_blocks_raw = [b for b in raw_dict.get("blocks", []) if b.get("type") == 0]
            text_blocks_raw.sort(key=lambda b: (round(b["bbox"][1], 1), round(b["bbox"][0], 1)))

            def _assign_tables_before(y_limit: float) -> None:
                for t in sorted_tables:
                    if t.table_index not in assigned_tables and t.bbox[1] <= y_limit:
                        t.section_number = current_sec_num
                        t.section_title = current_sec_title
                        t.subsection = current_subsec
                        assigned_tables.add(t.table_index)

            full_text_parts: List[str] = []

            for blk in text_blocks_raw:
                bbox = tuple(float(v) for v in blk["bbox"])
                y0, y1 = bbox[1], bbox[3]

                # Assemble lines within block
                lines_info = []
                for line in blk.get("lines", []):
                    spans = line.get("spans", [])
                    line_text = "".join(s.get("text", "") for s in spans)
                    line_text = re.sub(r"\s+", " ", line_text).strip()
                    if not line_text:
                        continue
                    sizes = [float(s.get("size", body_font)) for s in spans if s.get("text", "").strip()]
                    bold_flags = [bool(int(s.get("flags", 0)) & 16) for s in spans if s.get("text", "").strip()]
                    fonts = [str(s.get("font", "")) for s in spans if s.get("text", "").strip()]
                    avg_size = sum(sizes) / len(sizes) if sizes else body_font
                    is_bold = any(bold_flags) and (sum(bold_flags) >= len(bold_flags) * 0.6)
                    primary_font = fonts[0] if fonts else ""
                    lines_info.append((line_text, avg_size, is_bold, float(line["bbox"][1]), primary_font))

                if not lines_info:
                    continue

                joined = " ".join(li[0] for li in lines_info)
                full_text_parts.append(joined)

                # Filter repeated headers/footers and standalone page numbers
                norm = re.sub(r"\d+", "#", joined.lower())
                if (y0 < page_h * 0.10 or y1 > page_h * 0.90) and (
                    norm in repeated or STANDALONE_PAGE_NUM.match(joined.strip())
                ):
                    continue
                if STANDALONE_PAGE_NUM.match(joined.strip()):
                    continue

                # Skip text strictly inside extracted table bboxes (handled as structured table chunks)
                if any(_overlaps(bbox, tb) for tb in table_bboxes):
                    continue

                # Walk line by line inside block so headings inside a block are detected properly
                para_buffer: List[str] = []
                para_y0 = y0

                def _flush_para() -> None:
                    nonlocal para_buffer
                    if not para_buffer:
                        return
                    text = re.sub(r"\s+", " ", " ".join(para_buffer)).strip()
                    if text:
                        page_blocks.append(
                            TextBlock(
                                page_number=page_num,
                                y0=para_y0,
                                text=text,
                                section_number=current_sec_num,
                                section_title=current_sec_title,
                                subsection=current_subsec,
                                is_heading=False,
                            )
                        )
                    para_buffer = []

                for line_text, avg_size, is_bold, line_y, primary_font in lines_info:
                    _assign_tables_before(line_y)

                    parsed_sec = _parse_section_header(line_text)
                    is_vis_head = _is_visual_heading(line_text, avg_size, body_font, is_bold)
                    is_font_head = _is_distinct_font_heading(line_text, primary_font, body_font_family, avg_size)

                    if parsed_sec and (is_vis_head or is_font_head or re.match(r"^(section|part|chapter|article|regulation)\b", line_text, re.I) or avg_size >= body_font + 0.5):
                        _flush_para()
                        current_sec_num, current_sec_title = parsed_sec
                        current_subsec = ""
                        label = f"{current_sec_num}: {current_sec_title}" if current_sec_num != "General" else current_sec_title
                        if label not in page_sections_seen:
                            page_sections_seen.append(label)
                        page_blocks.append(
                            TextBlock(
                                page_number=page_num,
                                y0=line_y,
                                text=line_text,
                                section_number=current_sec_num,
                                section_title=current_sec_title,
                                subsection="",
                                is_heading=True,
                            )
                        )
                        continue

                    if is_font_head:
                        _flush_para()
                        current_sec_num = "General"
                        current_sec_title = line_text.strip(" :")
                        current_subsec = ""
                        if current_sec_title not in page_sections_seen:
                            page_sections_seen.append(current_sec_title)
                        page_blocks.append(
                            TextBlock(
                                page_number=page_num,
                                y0=line_y,
                                text=line_text,
                                section_number=current_sec_num,
                                section_title=current_sec_title,
                                subsection="",
                                is_heading=True,
                            )
                        )
                        continue

                    if is_vis_head and len(line_text) <= 85 and not para_buffer:
                        _flush_para()
                        # Check if it's a major heading without explicit numbering
                        if avg_size >= body_font + 1.8 or (is_bold and line_text.isupper()):
                            current_sec_num = current_sec_num if re.match(r"^\d+", current_sec_num) else "General"
                            current_sec_title = line_text.title() if line_text.isupper() else line_text
                            current_subsec = ""
                            label = f"{current_sec_num}: {current_sec_title}" if current_sec_num != "General" else current_sec_title
                            if label not in page_sections_seen:
                                page_sections_seen.append(label)
                        else:
                            current_subsec = line_text
                        page_blocks.append(
                            TextBlock(
                                page_number=page_num,
                                y0=line_y,
                                text=line_text,
                                section_number=current_sec_num,
                                section_title=current_sec_title,
                                subsection=current_subsec,
                                is_heading=True,
                            )
                        )
                        continue

                    if not para_buffer:
                        para_y0 = line_y
                    para_buffer.append(line_text)

                _flush_para()

            # Assign any tables sitting below the last text block on the page
            _assign_tables_before(page_h + 100)

            pages_out.append(
                ExtractedPage(
                    page_number=page_num,
                    blocks=page_blocks,
                    full_text="\n".join(full_text_parts).strip(),
                    sections_on_page=page_sections_seen
                    or [f"{current_sec_num}: {current_sec_title}" if current_sec_num != "General" else current_sec_title],
                )
            )

    return pages_out, total_pages
