"""Multi-document RAG verification using 3 distinct synthetic PDFs in an isolated temp directory.

Tests:
- Different filenames & page counts (1p, 3p, 2p)
- Independent incremental indexing (upsert never erases other documents)
- Persistence reload across simulated restart
- Search All Documents vs Search Selected Document (zero cross-document contamination)
- Exact dynamic citation filename, section, and page number
- Document deletion (removes ONLY target doc) & re-indexing (zero duplicate chunks)
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import pymupdf

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from app.config import Settings, UNAVAILABLE_MESSAGE  # noqa: E402
from app.ingestion.pipeline import IngestionManager  # noqa: E402
from app.rag.conversation import ConversationStore  # noqa: E402
from app.rag.pipeline import RAGPipeline  # noqa: E402
from app.vectorstore.embeddings import EmbeddingEngine  # noqa: E402
from app.vectorstore.store import HybridVectorStore  # noqa: E402


def _make_pdf(path: Path, pages: list[tuple[str, str]]) -> None:
    doc = pymupdf.open()
    for heading, body in pages:
        p = doc.new_page(width=595, height=842)
        p.insert_text((50, 60), heading, fontsize=14, fontname="hebo")
        p.insert_textbox(fitz_rect(50, 90, 545, 320), body, fontsize=11, fontname="helv")
    doc.save(str(path))
    doc.close()


def fitz_rect(x0, y0, x1, y1):
    return pymupdf.Rect(x0, y0, x1, y1)


class StubLLM:
    provider = "stub"
    model = "multidoc-test"

    def info(self):
        return {"provider": self.provider, "model": self.model, "configured": True, "message": "ok"}

    def generate(self, system_prompt, messages, temperature=None, max_tokens=None):
        txt = messages[-1]["content"]
        if "Rewritten standalone academic search query:" in txt:
            for line in txt.splitlines():
                if line.strip() and not line.startswith(("Recent", "Latest", "Rewritten", "(")):
                    last = line.strip()
            return last
        q_part = txt.split("<STUDENT_QUESTION>")[-1].split("</STUDENT_QUESTION>")[0].lower() if "<STUDENT_QUESTION>" in txt else txt.lower()
        if ("attendance" in q_part or "82%" in q_part) and "82%" in txt:
            return (
                "ANSWER:\nThe policy requires 82% attendance in every registered course.\n\n"
                "SOURCE DOCUMENT:\nAttendance_Policy_2026.pdf\n\n"
                "SECTION:\n1. ATTENDANCE THRESHOLD\n\n"
                "PAGE:\n1"
            )
        if ("curfew" in q_part or "hostel" in q_part) and "10:30 PM" in txt:
            return (
                "ANSWER:\nThe hostel curfew time is 10:30 PM on weekdays.\n\n"
                "SOURCE DOCUMENT:\nHostel_Guidelines_v3.pdf\n\n"
                "SECTION:\n3. HOSTEL CURFEW\n\n"
                "PAGE:\n3"
            )
        if ("borrow" in q_part or "books" in q_part) and "5 books" in txt:
            return (
                "ANSWER:\nStudents may borrow up to 5 books for 14 days.\n\n"
                "SOURCE DOCUMENT:\nLibrary_Handbook.pdf\n\n"
                "SECTION:\n2. BORROWING LIMITS\n\n"
                "PAGE:\n2"
            )
        return UNAVAILABLE_MESSAGE


class TestMultiDocumentRAG(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        docs_dir = self.root / "documents"
        docs_dir.mkdir(parents=True, exist_ok=True)

        self.pdf1 = docs_dir / "Attendance_Policy_2026.pdf"
        self.pdf2 = docs_dir / "Hostel_Guidelines_v3.pdf"
        self.pdf3 = docs_dir / "Library_Handbook.pdf"

        _make_pdf(
            self.pdf1,
            [
                ("1. ATTENDANCE THRESHOLD", "Students must maintain at least 82% attendance in every registered course to qualify for final exams."),
            ],
        )
        _make_pdf(
            self.pdf2,
            [
                ("1. HOSTEL ADMISSION", "All residential students must submit their signed anti-ragging declaration during check-in."),
                ("2. VISITOR TIMINGS", "Visitors are permitted in the common lobby between 4:00 PM and 7:00 PM on weekends."),
                ("3. HOSTEL CURFEW", "The hostel curfew time for all residents is 10:30 PM on weekdays and 11:00 PM on Saturdays."),
            ],
        )
        _make_pdf(
            self.pdf3,
            [
                ("1. LIBRARY MEMBERSHIP", "A valid student identity card is required to enter the central library."),
                ("2. BORROWING LIMITS", "Undergraduate students may borrow up to 5 books for a period of 14 days."),
            ],
        )

        self.settings = Settings(
            data_dir=self.root,
            documents_dir=docs_dir,
            index_dir=self.root / "index",
            embedding_provider="tfidf",
            embedding_allow_download=False,
            vector_store_backend="numpy",
            similarity_threshold=0.14,
        )
        self.emb = EmbeddingEngine(provider="tfidf", allow_download=False)
        self.store = HybridVectorStore(self.settings.index_dir, self.emb, preferred_backend="numpy")
        self.mgr = IngestionManager(self.settings, self.store)

    def tearDown(self):
        self.tmp.cleanup()

    def test_three_documents_isolation_persistence_delete_reindex(self):
        # 1. Upload & index all 3 distinct PDFs independently
        s1 = self.mgr.ingest_pdf(self.pdf1)
        self.assertEqual(s1.documents_count, 1)
        s2 = self.mgr.ingest_pdf(self.pdf2)
        self.assertEqual(s2.documents_count, 2)
        s3 = self.mgr.ingest_pdf(self.pdf3)
        self.assertEqual(s3.documents_count, 3)
        self.assertEqual(s3.total_pages, 1 + 3 + 2)

        listed = {d.filename: d for d in self.mgr.list_documents()}
        self.assertEqual(len(listed), 3)
        self.assertEqual(listed["Attendance_Policy_2026.pdf"].pages, 1)
        self.assertEqual(listed["Hostel_Guidelines_v3.pdf"].pages, 3)
        self.assertEqual(listed["Library_Handbook.pdf"].pages, 2)

        # 2. Simulate backend restart (reload index from disk)
        emb2 = EmbeddingEngine(provider="tfidf", allow_download=False)
        store2 = HybridVectorStore(self.settings.index_dir, emb2, preferred_backend="numpy")
        self.assertTrue(store2.load())
        self.assertEqual(len(store2.get_indexed_documents()), 3)

        rag = RAGPipeline(self.settings, store2, StubLLM(), ConversationStore())

        # 3. Search All Documents retrieves exact matching document + page
        r_hostel = rag.answer_question("What is the hostel curfew time?", search_mode="all")
        self.assertFalse(r_hostel.is_unavailable)
        self.assertEqual(r_hostel.source_document, "Hostel_Guidelines_v3.pdf")
        self.assertIn("3", r_hostel.pdf_page)

        r_lib = rag.answer_question("How many books can students borrow?", search_mode="all")
        self.assertFalse(r_lib.is_unavailable)
        self.assertEqual(r_lib.source_document, "Library_Handbook.pdf")
        self.assertIn("2", r_lib.pdf_page)

        # 4. Search Selected Document: ZERO cross-document contamination!
        r_cross = rag.answer_question(
            "What is the hostel curfew time?",
            search_mode="selected",
            selected_document="Library_Handbook.pdf",
        )
        self.assertTrue(r_cross.is_unavailable, "Selected-document mode must NOT leak content from another PDF!")

        r_scoped = rag.answer_question(
            "What is the minimum attendance threshold?",
            search_mode="selected",
            selected_document="Attendance_Policy_2026.pdf",
        )
        self.assertFalse(r_scoped.is_unavailable)
        self.assertEqual(r_scoped.source_document, "Attendance_Policy_2026.pdf")
        self.assertEqual(r_scoped.pdf_page, "1")

        # 5. Re-index Library_Handbook.pdf -> no duplicate chunks, other 2 docs untouched!
        mgr2 = IngestionManager(self.settings, store2)
        chunks_before = len(store2.chunks)
        mgr2.ingest_pdf(self.pdf3)
        self.assertEqual(len(store2.chunks), chunks_before)
        self.assertEqual(len(store2.get_indexed_documents()), 3)

        # 6. Delete Hostel_Guidelines_v3.pdf -> removes ONLY its chunks, others intact!
        removed = mgr2.delete_document("Hostel_Guidelines_v3.pdf")
        self.assertEqual(removed, "Hostel_Guidelines_v3.pdf")
        remaining = {d.filename for d in mgr2.list_documents()}
        self.assertEqual(remaining, {"Attendance_Policy_2026.pdf", "Library_Handbook.pdf"})
        r_gone = rag.answer_question("What is the hostel curfew time?", search_mode="all")
        self.assertTrue(r_gone.is_unavailable)


if __name__ == "__main__":
    unittest.main(verbosity=2)
