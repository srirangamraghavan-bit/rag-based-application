"""Offline OCR extraction for embedded table images in PDFs using RapidOCR + grid-line slicing.

Reconstructs bordered image tables into clean row/column matrices so RAG retrieval can answer
questions from tables that were pasted as PNG/JPEG screenshots inside university PDFs.
"""
from __future__ import annotations

import logging
import re
import unicodedata
from typing import List, Tuple

import numpy as np
import pymupdf

logger = logging.getLogger(__name__)

_RAPID_OCR_ENGINE = None


def _get_rapid_ocr():
    global _RAPID_OCR_ENGINE
    if _RAPID_OCR_ENGINE is None:
        try:
            from rapidocr_onnxruntime import RapidOCR

            _RAPID_OCR_ENGINE = RapidOCR(use_cls=False, text_score=0.05)
        except Exception as exc:
            logger.info("RapidOCR unavailable (%s)", exc)
            _RAPID_OCR_ENGINE = False
    return _RAPID_OCR_ENGINE if _RAPID_OCR_ENGINE is not False else None


def _group_lines(idxs: np.ndarray, max_gap: int = 3) -> List[int]:
    if idxs.size == 0:
        return []
    groups = [[int(idxs[0])]]
    for v in idxs[1:]:
        iv = int(v)
        if iv - groups[-1][-1] <= max_gap:
            groups[-1].append(iv)
        else:
            groups.append([iv])
    return [int(np.mean(g)) for g in groups]


def _detect_grid_lines(arr: np.ndarray) -> Tuple[List[int], List[int]]:
    """Detect dark horizontal/vertical table borders spanning >= 60% of the image."""
    gray = arr[:, :, :3].mean(axis=2)
    dark = gray < 135
    r_idx = np.where(dark.mean(axis=1) > 0.60)[0]
    c_idx = np.where(dark.mean(axis=0) > 0.60)[0]
    return _group_lines(r_idx), _group_lines(c_idx)


def _normalize_ocr_text(text: str) -> str:
    txt = unicodedata.normalize("NFKC", text or "").strip()
    return re.sub(r"\s+", " ", txt)


def _ocr_single_cell(engine, crop: np.ndarray) -> str:
    """Read a cropped cell using upscaled BGR RapidOCR (with det+rec fallback for multi-line cells)."""
    import cv2

    if crop.size == 0 or crop.shape[0] < 6 or crop.shape[1] < 6:
        return ""

    h, w = crop.shape[:2]
    gray = crop.mean(axis=2)
    ys, xs = np.where(gray < 190)
    if ys.size == 0:
        return ""

    # Multi-line wrapped cell (tall box): use full det+rec
    if h >= 44:
        padded = np.pad(crop, ((14, 14), (14, 14), (0, 0)), mode="constant", constant_values=255)
        if padded.shape[0] < 90:
            padded = cv2.resize(padded, (padded.shape[1] * 2, padded.shape[0] * 2), interpolation=cv2.INTER_CUBIC)
        bgr = cv2.cvtColor(padded, cv2.COLOR_RGB2BGR)
        result, _ = engine(bgr)
        if result:
            spans = []
            for box, text, _score in result:
                bxs = [pt[0] for pt in box]
                bys = [pt[1] for pt in box]
                spans.append((min(bys), min(bxs), _normalize_ocr_text(str(text))))
            spans.sort(key=lambda s: (round(s[0] / 14.0), s[1]))
            joined = " ".join(s[2] for s in spans if s[2]).strip()
            if joined:
                return joined

    # Single-line cell: tight-crop to ink bbox & upscale to crisp ~38px BGR for text_recognizer
    y0, y1 = max(0, int(ys.min()) - 2), min(h, int(ys.max()) + 3)
    x0, x1 = max(0, int(xs.min()) - 3), min(w, int(xs.max()) + 4)
    ink = crop[y0:y1, x0:x1]
    scale = max(2.0, 38.0 / max(ink.shape[0], 1))
    resized = cv2.resize(
        ink,
        (max(10, int(ink.shape[1] * scale)), max(10, int(ink.shape[0] * scale))),
        interpolation=cv2.INTER_CUBIC,
    )
    padded = np.pad(resized, ((6, 6), (18, 18), (0, 0)), mode="constant", constant_values=255)
    bgr = cv2.cvtColor(padded, cv2.COLOR_RGB2BGR)

    rec_fn = getattr(engine, "text_recognizer", None)
    if rec_fn is not None:
        res, _ = rec_fn([bgr])
        if res and res[0]:
            txt = _normalize_ocr_text(str(res[0][0]))
            if txt:
                return txt

    # Secondary fallback if rec returned empty (e.g., two stacked lines in a header cell)
    res2, _ = engine(bgr)
    if res2:
        parts = [_normalize_ocr_text(str(item[1])) for item in res2 if item[1]]
        return " ".join(p for p in parts if p).strip()
    return ""


def ocr_image_to_table_rows(image_bytes: bytes) -> List[List[str]]:
    """Extract structured table rows from embedded PNG/JPEG bytes."""
    engine = _get_rapid_ocr()
    if engine is None:
        return []

    try:
        pix = pymupdf.Pixmap(image_bytes)
        if pix.n - pix.alpha > 3:
            pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
        if pix.alpha:
            pix = pymupdf.Pixmap(pix, 0)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy()

        r_lines, c_lines = _detect_grid_lines(arr)
        if len(r_lines) >= 3 and len(c_lines) >= 3:
            rows_out: List[List[str]] = []
            for ri in range(len(r_lines) - 1):
                y0, y1 = r_lines[ri] + 2, r_lines[ri + 1] - 2
                if y1 - y0 < 8:
                    continue
                row_cells = [
                    _ocr_single_cell(engine, arr[y0:y1, c_lines[ci] + 2 : c_lines[ci + 1] - 2, :3])
                    for ci in range(len(c_lines) - 1)
                ]
                if any(row_cells):
                    rows_out.append(row_cells)
            if rows_out:
                return rows_out
    except Exception as exc:
        logger.warning("Embedded image OCR table extraction failed: %s", exc)
    return []
