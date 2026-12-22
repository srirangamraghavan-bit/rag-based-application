"""10-Category NLP & RAG Evaluation Suite against actual uploaded PDFs & live Gemma 4."""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from app.dependencies import get_container  # noqa: E402
from app.rag.query_analyzer import analyze_query  # noqa: E402

TEST_CASES = [
    ("T01_direct_factual", "direct_factual", "What is the minimum attendance needed for course promotion?", "selected", "Problem 1 KLH_Document.pdf", False, ["85"]),
    ("T02_how_mechanism", "how_question", "how does backpropagation work in neural nets", "selected", "CO3_Notes.pdf", False, ["chain rule", "gradient"]),
    ("T03_why_reason", "why_question", "Why is regularisation used in deep learning?", "selected", "deepL.pdf", False, ["generalization", "error"]),
    ("T04_comparison", "comparison", "diff btw minor and double major", "selected", "Problem 1 KLH_Document.pdf", False, ["20", "40"]),
    ("T05_grammar_typos", "grammar_mistakes", "wat hapens if my att is low can i rite exam", "selected", "Problem 1 KLH_Document.pdf", False, ["dt", "attendance"]),
    ("T06_synonym", "synonym_based", "What is the penalty for pretending to be another student in an exam?", "selected", "Problem 1 KLH_Document.pdf", False, ["impersonat", "expelled"]),
    ("T07_followup_a", "followup_turn_1", "What is regularization?", "selected", "deepL.pdf", False, ["error"]),
    ("T07_followup_b", "followup_turn_2", "What are its types?", "selected", "deepL.pdf", False, ["regularization"]),
    ("T08_multi_passage", "multi_passage", "What are the conditions for First Class with Distinction, and does taking a supplementary exam affect it?", "selected", "Problem 1 KLH_Document.pdf", False, ["distinction"]),
    ("T09_table_lookup", "table_question", "Under absolute grading, what letter grade and grade point does 72% get?", "selected", "Problem 1 KLH_Document.pdf", False, ["8"]),
    ("T10_unsupported", "unsupported_question", "What is the recipe for chocolate cake?", "all", None, True, []),
]


def run() -> int:
    c = get_container()
    results = []
    for cid, cat, q, mode, doc, expect_unavail, must_tokens in TEST_CASES:
        sid = "eval_followup" if cid.startswith("T07_") else f"eval_{cid}"
        qa = analyze_query(q, has_history=(cid == "T07_followup_b"))
        resp = c.rag.answer_question(q, session_id=sid, search_mode=mode, selected_document=doc)

        ans_l = resp.answer.lower()
        hits_tok = [t for t in must_tokens if t.lower() in ans_l]
        tok_ok = (len(hits_tok) == len(must_tokens)) if must_tokens else True
        unavail_ok = resp.is_unavailable == expect_unavail
        has_struct = ("|" in resp.answer) if cat == "comparison" else True
        citation_ok = (True if expect_unavail else bool(resp.source_document and resp.pdf_page != "N/A"))

        passed = unavail_ok and citation_ok and (True if expect_unavail else bool(hits_tok))
        rec = {
            "id": cid,
            "category": cat,
            "query": q,
            "detected_intent": qa.intent,
            "rewritten_query": resp.rewritten_query,
            "source_document": resp.source_document,
            "section": resp.source,
            "pdf_page": resp.pdf_page,
            "confidence": resp.confidence,
            "is_unavailable": resp.is_unavailable,
            "expected_unavailable": expect_unavail,
            "token_hits": hits_tok,
            "must_tokens": must_tokens,
            "has_table_in_answer": has_struct,
            "citation_ok": citation_ok,
            "unavail_ok": unavail_ok,
            "passed": passed,
            "latency_ms": resp.latency_ms,
            "answer_preview": resp.answer[:450],
        }
        results.append(rec)
        print(
            f"[{cid}] {'PASS' if passed else 'CHECK'} | intent={qa.intent:17s} | "
            f"conf={resp.confidence:.3f} | unavail={str(resp.is_unavailable):5s} | "
            f"page={resp.pdf_page:8s} | {resp.latency_ms:5d}ms | hits={hits_tok}"
        )
        print(f"   rewritten: {resp.rewritten_query}")
        print(f"   answer: {resp.answer[:260].replace(chr(10), ' ')}")

    out_path = BACKEND_DIR / "tests" / "nlp_eval_results.json"
    out_path.write_text(
        json.dumps(
            {
                "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                "passed": sum(1 for r in results if r["passed"]),
                "total": len(results),
                "results": results,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\nSUMMARY: {sum(1 for r in results if r['passed'])}/{len(results)} passed -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
