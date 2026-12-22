"""Evaluation runner for the 10 official Genesis AI 1.0 hackathon test queries.

Records:
- Generated answer
- Retrieved passages (section, page, content type, score, snippet)
- Expected source pages (if configured in test_queries.json)
- Actual source document, section, and page citations
- Retrieval quality metrics & keyword/grounding checks

Usage:
    .venv\\Scripts\\python.exe backend\\tests\\run_evaluation.py --queries backend\\tests\\test_queries.json
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from app.dependencies import get_container  # noqa: E402


def evaluate(queries_path: Path, report_dir: Path) -> int:
    data = json.loads(queries_path.read_text(encoding="utf-8"))
    container = get_container()

    if not container.vector_store.is_ready:
        print("ERROR: Knowledge base is empty. Upload and index KLH_Document.pdf first.")
        return 1

    llm_info = container.llm_client.info()
    if not llm_info["configured"]:
        print(f"ERROR: LLM not configured: {llm_info['message']}")
        return 1

    results = []
    for item in data:
        query = item["query"].strip()
        if query.startswith("REPLACE_WITH_"):
            print(f"SKIP {item['id']}: placeholder query.")
            continue

        resp = container.rag.answer_question(question=query, session_id=f"eval_{item['id']}")
        ans_lower = resp.answer.lower()
        expected_kws = item.get("expected_keywords", [])
        kw_hits = [kw for kw in expected_kws if kw.lower() in ans_lower]
        kw_ratio = (len(kw_hits) / len(expected_kws)) if expected_kws else None

        exp_page = item.get("expected_page")
        page_pass = (str(exp_page) in resp.pdf_page) if exp_page else None

        exp_sec = (item.get("expected_section") or "").strip().lower()
        sec_pass = (exp_sec in resp.source.lower()) if exp_sec else None

        unavail_expected = bool(item.get("is_unsupported", False))
        unavail_pass = resp.is_unavailable == unavail_expected

        retrieved_passages = [
            {
                "chunk_id": c.chunk_id,
                "document_name": c.doc_name,
                "section_number": c.section_number,
                "section_name": c.section_title,
                "page_number": c.page_number,
                "content_type": c.content_type,
                "score": c.score,
                "semantic_score": c.semantic_score,
                "lexical_score": c.lexical_score,
                "snippet": c.snippet,
            }
            for c in resp.citations
        ]

        results.append(
            {
                "id": item["id"],
                "category": item.get("category", ""),
                "query": query,
                "rewritten_query": resp.rewritten_query,
                "generated_answer": resp.answer,
                "source_document": resp.source_document or container.vector_store.manifest.get("active_document", ""),
                "actual_section_citations": resp.source,
                "actual_page_citations": resp.pdf_page,
                "expected_source_pages": exp_page,
                "confidence": resp.confidence,
                "retrieval_count": resp.retrieval_count,
                "table_retrieved": any(c.content_type == "table" for c in resp.citations),
                "is_unavailable": resp.is_unavailable,
                "keyword_hits": kw_hits,
                "keyword_coverage": round(kw_ratio, 2) if kw_ratio is not None else None,
                "page_match": page_pass,
                "section_match": sec_pass,
                "unsupported_handling_match": unavail_pass,
                "answer_correctness_review": "PENDING_MANUAL_PDF_CHECK",
                "retrieved_passages": retrieved_passages,
                "latency_ms": resp.latency_ms,
            }
        )
        print(
            f"[{item['id']}] conf={resp.confidence:.3f} | hits={resp.retrieval_count} | "
            f"table={any(c.content_type == 'table' for c in resp.citations)} | "
            f"page={resp.pdf_page} | unavail={resp.is_unavailable} | {resp.latency_ms}ms"
        )

    report_dir.mkdir(parents=True, exist_ok=True)
    json_out = report_dir / "evaluation_results.json"
    md_out = report_dir / "EVALUATION_REPORT.md"
    json_out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    avg_conf = sum(r["confidence"] for r in results) / len(results) if results else 0.0
    answered = sum(1 for r in results if not r["is_unavailable"])
    with_tables = sum(1 for r in results if r["table_retrieved"])

    lines = [
        "# Academic Rules Assistant — Official 10-Query Evaluation Report",
        "",
        f"- **Generated:** {datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z')}",
        f"- **Source Document:** `{container.vector_store.manifest.get('active_document')}`",
        f"- **Total Indexed Pages:** {container.vector_store.manifest.get('total_pages')}",
        f"- **Total Indexed Chunks:** {container.vector_store.manifest.get('total_chunks')} "
        f"(Tables: {container.vector_store.manifest.get('table_chunks')})",
        f"- **LLM Engine:** `{llm_info['provider']} / {llm_info['model']}`",
        f"- **Embedding Model:** `{container.embedding_engine.backend_name} / {container.embedding_engine.model_name}`",
        f"- **Vector Database:** `{container.vector_store.backend_name}`",
        f"- **Queries Evaluated:** {len(results)} | **Answered:** {answered} | **Avg Confidence:** {avg_conf:.3f} | **Table-Backed:** {with_tables}",
        "",
        "| ID | Category | Confidence | Chunks | Table | Actual Pages | Expected Pages | Status | Latency |",
        "| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        lines.append(
            f"| {r['id']} | {r['category']} | {r['confidence']:.3f} | {r['retrieval_count']} | "
            f"{'Yes' if r['table_retrieved'] else 'No'} | {r['actual_page_citations']} | "
            f"{r['expected_source_pages'] or '—'} | {'Unavailable' if r['is_unavailable'] else 'Answered'} | {r['latency_ms']} ms |"
        )

    lines.append("")
    lines.append("## Detailed Query Results & Retrieved Evidence")
    for r in results:
        lines.extend(
            [
                "",
                f"### {r['id']}: {r['query']}",
                f"- **Rewritten Query:** {r['rewritten_query']}",
                f"- **Source Document:** `{r['source_document']}`",
                f"- **Actual Section Citation:** {r['actual_section_citations']}",
                f"- **Actual Page Citation:** {r['actual_page_citations']}",
                f"- **Expected Source Page(s):** {r['expected_source_pages'] or 'Verify against PDF'}",
                f"- **Keyword Coverage:** {r['keyword_coverage']} (`{', '.join(r['keyword_hits'])}`)",
                "",
                "```text",
                f"ANSWER:\n{r['generated_answer']}\n\n"
                f"SOURCE DOCUMENT:\n{r['source_document']}\n\n"
                f"SECTION:\n{r['actual_section_citations']}\n\n"
                f"PAGE:\n{r['actual_page_citations']}",
                "```",
                "",
                "**Top Retrieved Passages:**",
            ]
        )
        for p in r["retrieved_passages"][:4]:
            lines.append(
                f"- `[Page {p['page_number']} | {p['content_type']} | score={p['score']:.3f}]` "
                f"**{p['section_number']} — {p['section_name']}**: {p['snippet'][:220].replace(chr(10), ' ')}..."
            )

    md_out.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nSaved JSON report: {json_out}")
    print(f"Saved Markdown report: {md_out}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Run RAG evaluation on the 10 official hackathon queries.")
    parser.add_argument("--queries", type=Path, default=Path(__file__).parent / "test_queries.json")
    parser.add_argument("--out", type=Path, default=BACKEND_DIR.parent / "docs")
    args = parser.parse_args()
    return evaluate(args.queries, args.out)


if __name__ == "__main__":
    raise SystemExit(main())
