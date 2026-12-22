"""Accurate PDF table extraction using PyMuPDF (with optional pdfplumber support)."""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import pymupdf as fitz  # PyMuPDF

logger = logging.getLogger(__name__)


@dataclass
class ExtractedTable:
    page_number: int
    table_index: int
    bbox: Tuple[float, float, float, float]
    headers: List[str]
    rows: List[List[str]]
    markdown: str
    linearized_text: str
    caption: str = ""
    extractor: str = "pymupdf"
    section_number: str = "General"
    section_title: str = "Academic Regulations"
    subsection: str = ""


def _clean_cell(val: object) -> str:
    if val is None:
        return ""
    text = str(val).replace("\r", " ").replace("\n", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text.replace("|", "\\|")


def _normalize_rows(raw_rows: List[List[object]]) -> Tuple[List[str], List[List[str]]]:
    cleaned: List[List[str]] = []
    max_cols = 0
    for row in raw_rows:
        if not row:
            continue
        cells = [_clean_cell(c) for c in row]
        if any(cells):
            cleaned.append(cells)
            max_cols = max(max_cols, len(cells))

    if not cleaned or max_cols == 0:
        return [], []

    # Pad rows to equal width
    normalized = [r + [""] * (max_cols - len(r)) for r in cleaned]

    # Forward-fill blank merged header/first row cells if needed? Keep faithful!
    headers = normalized[0]
    # If first row is mostly empty, synthesize column names
    non_empty_headers = sum(1 for h in headers if h)
    if non_empty_headers == 0:
        headers = [f"Column {i + 1}" for i in range(max_cols)]
        data_rows = normalized[1:]
    else:
        headers = [h if h else f"Col {i + 1}" for i, h in enumerate(headers)]
        data_rows = normalized[1:]

    return headers, data_rows


def _to_markdown(headers: List[str], rows: List[List[str]]) -> str:
    if not headers:
        return ""
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        padded = row + [""] * (len(headers) - len(row))
        lines.append("| " + " | ".join(padded[: len(headers)]) + " |")
    return "\n".join(lines)


def _linearize(headers: List[str], rows: List[List[str]], caption: str = "") -> str:
    parts: List[str] = []
    if caption:
        parts.append(f"Table: {caption}")
    parts.append("Columns: " + ", ".join(headers))
    for idx, row in enumerate(rows, start=1):
        pairs = []
        for h, val in zip(headers, row):
            if val:
                pairs.append(f"{h}: {val}")
        if pairs:
            parts.append(f"Row {idx} — " + "; ".join(pairs))
    return "\n".join(parts)


def _find_caption_above(page: fitz.Page, bbox: Tuple[float, float, float, float]) -> str:
    """Look just above the table bounding box for a caption like 'Table 3.1: Grading System'."""
    x0, y0, x1, y1 = bbox
    search_rect = fitz.Rect(max(0, x0 - 20), max(0, y0 - 52), min(page.rect.width, x1 + 20), y0 + 2)
    text = page.get_text("text", clip=search_rect).strip()
    if not text:
        return ""
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return ""
    # Prefer line starting with Table / Schedule / Annexure / Note
    for ln in reversed(lines):
        if re.match(r"^(table|schedule|annexure|chart|list)\b", ln, re.IGNORECASE):
            return ln[:180]
    candidate = lines[-1]
    if 4 <= len(candidate) <= 140 and not candidate.endswith("."):
        return candidate
    return ""


def _extract_with_pymupdf(pdf_path: Path) -> List[ExtractedTable]:
    extracted: List[ExtractedTable] = []
    with fitz.open(str(pdf_path)) as doc:
        for page_idx, page in enumerate(doc):
            page_num = page_idx + 1
            try:
                finder = page.find_tables()
            except Exception as exc:
                logger.warning("PyMuPDF find_tables failed on page %s: %s", page_num, exc)
                continue

            tables = getattr(finder, "tables", []) or []
            t_idx = 0
            for tbl in tables:
                try:
                    raw_rows = tbl.extract()
                except Exception as exc:
                    logger.warning("Table extract failed on page %s: %s", page_num, exc)
                    continue
                headers, rows = _normalize_rows(raw_rows)
                # Ignore degenerate 1x1 layout boxes
                if len(headers) < 2 and len(rows) < 2:
                    continue
                if len(rows) == 0:
                    continue
                # Filter false-positive boxes with mostly single-char noise
                total_text = " ".join(headers + [c for r in rows for c in r]).strip()
                if len(total_text) < 12:
                    continue

                t_idx += 1
                bbox = tuple(float(v) for v in tbl.bbox)
                caption = _find_caption_above(page, bbox)
                extracted.append(
                    ExtractedTable(
                        page_number=page_num,
                        table_index=t_idx,
                        bbox=bbox,
                        headers=headers,
                        rows=rows,
                        markdown=_to_markdown(headers, rows),
                        linearized_text=_linearize(headers, rows, caption=caption),
                        caption=caption,
                        extractor="pymupdf",
                    )
                )
    return extracted


def _extract_with_pdfplumber(pdf_path: Path) -> List[ExtractedTable]:
    import pdfplumber  # Optional dependency

    extracted: List[ExtractedTable] = []
    with fitz.open(str(pdf_path)) as fdoc, pdfplumber.open(str(pdf_path)) as pdoc:
        for page_idx, ppage in enumerate(pdoc.pages):
            page_num = page_idx + 1
            fpage = fdoc[page_idx]
            try:
                found = ppage.find_tables()
            except Exception as exc:
                logger.warning("pdfplumber find_tables failed on page %s: %s", page_num, exc)
                continue
            t_idx = 0
            for tbl in found:
                raw_rows = tbl.extract()
                headers, rows = _normalize_rows(raw_rows)
                if len(headers) < 2 and len(rows) < 2:
                    continue
                if not rows:
                    continue
                t_idx += 1
                bbox = tuple(float(v) for v in tbl.bbox)
                caption = _find_caption_above(fpage, bbox)
                extracted.append(
                    ExtractedTable(
                        page_number=page_num,
                        table_index=t_idx,
                        bbox=bbox,
                        headers=headers,
                        rows=rows,
                        markdown=_to_markdown(headers, rows),
                        linearized_text=_linearize(headers, rows, caption=caption),
                        caption=caption,
                        extractor="pdfplumber",
                    )
                )
    return extracted


def _extract_embedded_image_tables(pdf_path: Path, existing: List[ExtractedTable]) -> List[ExtractedTable]:
    """Automatically OCR large embedded images that look like bordered tables (e.g., pasted grading scales)."""
    from app.ingestion.image_ocr import ocr_image_to_table_rows

    extra: List[ExtractedTable] = []
    max_idx_by_page: dict[int, int] = {}
    for t in existing:
        max_idx_by_page[t.page_number] = max(max_idx_by_page.get(t.page_number, 0), t.table_index)

    with fitz.open(str(pdf_path)) as doc:
        for page_idx, page in enumerate(doc):
            page_num = page_idx + 1
            imgs = page.get_images(full=True)
            if not imgs:
                continue
            for img_info in imgs:
                xref, width, height = img_info[0], img_info[2], img_info[3]
                # Skip tiny inline symbols/logos/formulas
                if width < 220 or height < 100:
                    continue
                try:
                    rects = page.get_image_rects(xref)
                    bbox = tuple(float(v) for v in rects[0]) if rects else (0.0, 0.0, float(width), float(height))
                    base = doc.extract_image(xref)
                    img_bytes = base.get("image", b"")
                    if not img_bytes:
                        continue
                    raw_rows = ocr_image_to_table_rows(img_bytes)
                    if not raw_rows or len(raw_rows) < 2:
                        continue
                    headers, rows = _normalize_rows(raw_rows)
                    if len(headers) < 2 or not rows:
                        continue

                    next_idx = max_idx_by_page.get(page_num, 0) + 1
                    max_idx_by_page[page_num] = next_idx
                    caption = _find_caption_above(page, bbox)
                    extra.append(
                        ExtractedTable(
                            page_number=page_num,
                            table_index=next_idx,
                            bbox=bbox,
                            headers=headers,
                            rows=rows,
                            markdown=_to_markdown(headers, rows),
                            linearized_text=_linearize(headers, rows, caption=caption),
                            caption=caption or f"Embedded Table {next_idx} (Page {page_num})",
                            extractor="rapidocr-image-table",
                        )
                    )
                    logger.info(
                        "Extracted embedded image table on page %d (%dx%d, %d rows)",
                        page_num,
                        width,
                        height,
                        len(rows),
                    )
                except Exception as exc:
                    logger.warning("Failed embedded image table OCR on page %d: %s", page_num, exc)
    return extra


def extract_tables(pdf_path: Path, extractor: str = "auto") -> Tuple[List[ExtractedTable], str]:
    """Extract both vector tables and embedded image tables from every page."""
    mode = (extractor or "auto").lower()
    used = "pymupdf"
    tables: List[ExtractedTable] = []

    if mode == "pdfplumber":
        try:
            tables, used = _extract_with_pdfplumber(pdf_path), "pdfplumber"
        except ImportError:
            logger.warning("pdfplumber not installed; falling back to PyMuPDF find_tables().")
            tables, used = _extract_with_pymupdf(pdf_path), "pymupdf"
    else:
        if mode == "auto":
            try:
                import pdfplumber  # noqa: F401

                found = _extract_with_pdfplumber(pdf_path)
                if found:
                    tables, used = found, "pdfplumber"
            except ImportError:
                pass
            except Exception as exc:
                logger.warning("pdfplumber error (%s); falling back to PyMuPDF.", exc)
        if not tables:
            tables, used = _extract_with_pymupdf(pdf_path), "pymupdf"

    # Also detect & OCR embedded image-based tables (critical for scanned/screenshot tables)
    image_tables = _extract_embedded_image_tables(pdf_path, tables)
    if image_tables:
        tables.extend(image_tables)
        used = f"{used}+rapidocr"

    return tables, used
