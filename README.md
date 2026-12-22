# KLH University — Academic Rules Assistant
### Genesis AI 1.0 Hackathon

A production-quality, document-grounded **Retrieval-Augmented Generation (RAG)** web application that answers student questions about KLH University academic regulations **exclusively from `KLH Document.pdf`**, complete with **table extraction**, **hybrid semantic + lexical search**, **conversational memory**, **exact section & PDF page citations**, **live PDF page preview**, and an **Admin Dashboard**.

---

## Architecture Overview

```text
STUDENT QUESTION
      ↓
Input Validation & Prompt-Injection Guard
      ↓
LLM Question Understanding & Conversational Query Rewriting
      ↓
Query Embedding (SentenceTransformers / HF Transformers / TF-IDF offline fallback)
      ↓
Hybrid Search (FAISS / ChromaDB / NumPy Cosine + Okapi BM25 + RRF)
      ↓
Metadata & Table-Aware Reranker
      ↓
Context Validation & Grounding Threshold Gate
      ↓  (if below threshold → exact refusal message)
Pre-trained LLM (Google Gemini / OpenAI / Groq Llama / Mistral / local Ollama gemma4)
      ↓
Citation Verification & Mandatory Format Enforcement (ANSWER / SOURCE / PDF PAGE)
      ↓
Interactive Response + Clickable PDF Page Preview Cards
```

---

## Key Features

- **Document-Only Grounding**: Strictly answers from retrieved passages in `KLH Document.pdf`. Never invents rules or uses external knowledge. Returns the exact mandated refusal string when information is absent.
- **Full PDF + Table Ingestion**: Uses **PyMuPDF (`fitz`)** (with optional `pdfplumber`) to extract text, preserve headings, section numbers, and PDF page numbers, AND extract bordered tables into both **Markdown** and **linearized row sentences** so tabular regulations (grading scales, marks ranges, credit requirements) are retrieved accurately.
- **Multi-Provider Pre-trained LLM Integration**:
  - **Local Ollama** (`gemma4:latest` auto-detected — zero API key, $0 cost!)
  - **Google Gemini API** (`gemini-2.5-flash`)
  - **OpenAI API** (`gpt-4o-mini`)
  - **Groq API** (`llama-3.3-70b-versatile`)
  - **Mistral API** (`mistral-small-latest`)
- **Hybrid Retrieval & Reranking**: Combines dense embeddings (`BAAI/bge-small-en-v1.5` / `all-MiniLM-L6-v2` via `sentence-transformers` or `transformers`) with **Okapi BM25** exact-term matching and **Reciprocal Rank Fusion**, followed by a section-heading & table-aware reranker. Supports **FAISS**, **ChromaDB**, or the built-in persistent **NumPy cosine vector store**.
- **Conversational Memory**: Resolves contextual follow-ups (*"What happens if I fail to maintain it?"*) per chat session without ever overriding official document text.
- **Admin Dashboard**: Upload/replace `KLH Document.pdf`, monitor all 6 ingestion stages live, inspect extracted pages/chunks/tables/sections, adjust Top-K / similarity threshold / hybrid weight / reranking, and trigger one-click re-indexing.
- **Clickable PDF Source Preview**: Clicking any citation badge opens a modal showing the **actual rendered PDF page image** plus a tab for extracted text and structured Markdown tables.
- **Security**: Environment-based API key handling (never exposed to frontend), optional `ADMIN_API_KEY`, PDF magic-byte validation, filename sanitization, rate-limit retries, and XML-delimited prompt-injection protection.

---

## Project Structure

```text
Hackathon 1.0/
├── backend/
│   ├── app/
│   │   ├── api/            # health.py, chat.py, admin.py
│   │   ├── ingestion/      # text_extractor.py, table_extractor.py, chunker.py, pipeline.py
│   │   ├── llm/            # client.py (Ollama, Gemini, OpenAI, Groq, Mistral)
│   │   ├── models/         # schemas.py (Pydantic models)
│   │   ├── rag/            # prompts.py, conversation.py, reranker.py, citations.py, pipeline.py
│   │   ├── vectorstore/    # embeddings.py, store.py
│   │   ├── config.py
│   │   ├── dependencies.py
│   │   └── main.py
│   ├── data/
│   │   ├── documents/      # Place KLH Document.pdf here (or upload via Admin Dashboard)
│   │   └── index/          # Persisted vector index, chunks.json, manifest.json
│   ├── tests/
│   │   ├── test_pipeline.py
│   │   ├── test_queries.json
│   │   └── run_evaluation.py
│   ├── requirements.txt
│   └── .env.example
├── frontend/
│   ├── src/
│   │   ├── api/client.js
│   │   ├── components/     # Sidebar, LandingHero, ChatView, MessageBubble, CitationCard, PdfPreviewModal, AdminDashboard, Toast
│   │   ├── utils/format.js
│   │   ├── App.jsx
│   │   └── index.css
│   ├── package.json
│   ├── tailwind.config.js
│   └── vite.config.js
├── run_backend.ps1
├── run_frontend.ps1
└── README.md
```

---

## Quick Start

### 1. Configure Environment (Optional for Local Ollama)
Copy `backend/.env.example` to `backend/.env`:
```powershell
Copy-Item backend\.env.example backend\.env
```

- **Option A — Local Ollama ($0, no API key needed):** Make sure Ollama is running (`ollama serve`). With `LLM_PROVIDER=auto`, the backend automatically connects to your local `gemma4:latest` model.
- **Option B — Google Gemini API (recommended for cloud speed):** Get a free key from Google AI Studio (`https://aistudio.google.com/app/apikey`) and set `GEMINI_API_KEY=...` in `backend/.env`.
- **Option C — OpenAI / Groq (Llama) / Mistral:** Set `OPENAI_API_KEY`, `GROQ_API_KEY`, or `MISTRAL_API_KEY` in `backend/.env`.

### 2. Install Dependencies
**Backend:**
```powershell
cd backend
pip install -r requirements.txt
# Optional enhanced vector DB / table extraction / sentence-transformers wrapper:
# pip install sentence-transformers faiss-cpu pdfplumber
```

**Frontend:**
```powershell
cd frontend
npm install
```

### 3. Add & Index `KLH Document.pdf`
Either:
- Upload `KLH Document.pdf` directly from the **Admin Dashboard** in the web UI, **OR**
- Copy `KLH Document.pdf` into `backend/data/documents/` and restart the backend (it auto-discovers and indexes it automatically!).

### 4. Launch the Application
Terminal 1 (Backend):
```powershell
.\run_backend.ps1
```
Backend API & Swagger docs: `http://127.0.0.1:8000/docs`

Terminal 2 (Frontend):
```powershell
.\run_frontend.ps1
```
Web UI: `http://localhost:5173`

---

## Testing & Official 10-Query Evaluation

### Run Automated Pipeline Unit Tests
```powershell
python backend/tests/test_pipeline.py
```

### Evaluate the 10 Official Hackathon Queries
1. Paste the exact 10 queries from your hackathon handout into `backend/tests/test_queries.json`.
2. Make sure `KLH Document.pdf` is indexed and your LLM (Ollama or cloud key) is active.
3. Run:
```powershell
python backend/tests/run_evaluation.py --queries backend/tests/test_queries.json
```
This outputs:
- `docs/evaluation_results.json`
- `docs/EVALUATION_REPORT.md`

---

## Response Format Contract

Every grounded answer follows the required format:

```text
ANSWER:
[Clear explanation grounded strictly in KLH Document.pdf]

SOURCE:
[Section name and section number]

PDF PAGE:
[Page number(s)]
```

When information is absent from the PDF, the system returns:

```text
Sorry, the requested information is not available in the provided academic regulations document.
```

---

## API Endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | System, LLM, embedding, vector DB, and KB readiness status |
| `GET` | `/api/suggestions` | Welcome message and suggested student questions |
| `POST` | `/api/chat` | Run full RAG pipeline with session memory & citations |
| `GET` | `/api/sessions` | List chat history sessions |
| `GET` | `/api/sessions/{id}` | Retrieve messages for a session |
| `POST` | `/api/sessions/{id}/clear` | Clear chat messages in a session |
| `DELETE` | `/api/sessions/{id}` | Delete a session |
| `GET` | `/api/admin/status` | Live 6-stage ingestion pipeline status |
| `GET` | `/api/admin/documents` | List stored/indexed PDF documents |
| `POST` | `/api/admin/upload` | Upload/replace PDF and automatically re-index |
| `POST` | `/api/admin/reindex` | Re-index the active (or specified) PDF |
| `DELETE` | `/api/admin/documents/{name}` | Delete a stored PDF (and clear index if active) |
| `PATCH` | `/api/admin/settings` | Update Top-K, similarity threshold, hybrid alpha, reranking |
| `GET` | `/api/document/page/{n}` | Extracted text, sections, and Markdown tables for page `n` |
| `GET` | `/api/document/page/{n}/image` | Rendered PNG image of official PDF page `n` |
