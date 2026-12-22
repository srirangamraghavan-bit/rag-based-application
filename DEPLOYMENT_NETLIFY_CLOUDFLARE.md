# Deploying Academic Rules Assistant (Option A)
## Netlify Frontend + Cloudflare Tunnel + Local Ollama (`gemma4:latest`)

This guide keeps your **exact local Ollama `gemma4:latest` model**, **`BAAI/bge-small-en-v1.5` embeddings**, **RapidOCR table extraction**, **multi-document vector index**, and **live SSE streaming** completely unchanged at **$0 cost**.

```text
Student Browser (Desktop / Mobile)
            ↓  HTTPS
Netlify (React + Vite Static Frontend)
            ↓  HTTPS (VITE_API_BASE_URL)
Cloudflare Tunnel (https://xxxx.trycloudflare.com)
            ↓  Local Loopback
Your PC: FastAPI Backend (http://127.0.0.1:8000)
            ├── BAAI/bge-small-en-v1.5 (local cache)
            ├── RapidOCR + PyMuPDF
            ├── Persistent Index (backend/data/)
            └── Ollama (gemma4:latest, local)
```

> **Important:** While your Netlify website is live, keep your PC awake with **3 terminals running** (Backend + Cloudflare Tunnel + Ollama). Never commit `.env` files, API keys, or confidential `*.pdf` files to GitHub!

---

## Step 1: Secure Your Local Backend Before Going Public (Recommended)

Because Cloudflare Tunnel gives your backend a public HTTPS URL, protect Admin upload/delete/reindex actions with a password:

1. Copy `backend/.env.example` to `backend/.env` (if not already created):
   ```powershell
   Copy-Item backend\.env.example backend\.env
   ```
2. Open `backend/.env` and set a strong secret:
   ```env
   ADMIN_API_KEY=choose-a-strong-secret-password
   ```
   *(Enter this same value in the Admin Dashboard's "Admin API Key" field when uploading/deleting PDFs.)*

---

## Step 2: Create a Private GitHub Repository & Push Your Code

> **Safety Check:** `.gitignore` already blocks all `*.pdf`, `backend/.env`, `backend/data/index/*`, `backend/data/logs/*`, and `docs/EVALUATION_REPORT.md` so no secrets or confidential PDFs are uploaded!

1. Log in to [GitHub](https://github.com) and click **New repository**.
2. Name it e.g. `klh-academic-rules-assistant`.
3. Select **Private** (recommended). Do **not** check "Add a README".
4. Click **Create repository**, then run these commands in your project folder (replacing `<YOUR-USERNAME>`):
   ```powershell
   git remote add origin https://github.com/<YOUR-USERNAME>/klh-academic-rules-assistant.git
   git push -u origin main
   git push -u origin deploy/netlify-cloudflare
   ```

---

## Step 3: Install & Start Cloudflare Tunnel (HTTPS for Your Backend)

1. Install `cloudflared` once on Windows:
   ```powershell
   winget install --id Cloudflare.cloudflared -e
   ```
2. Close and reopen PowerShell.
3. **Terminal 1 — Start Ollama** (if not already running in tray):
   ```powershell
   ollama serve
   ```
4. **Terminal 2 — Start FastAPI Backend**:
   ```powershell
   .\run_backend.ps1
   ```
   Confirm `http://127.0.0.1:8000/api/health` loads in your browser.
5. **Terminal 3 — Start Cloudflare HTTPS Tunnel**:
   ```powershell
   .\run_tunnel.ps1
   ```
6. Look for the generated HTTPS URL printed by Cloudflare, like:
   ```text
   https://example-words-here.trycloudflare.com
   ```
   **Copy that URL** (without a trailing slash!).
7. Quick test in your browser: open `https://example-words-here.trycloudflare.com/api/health` — you should see JSON with `"status": "ok"` and `"knowledge_base_ready": true`!

> **Note:** A free Quick Tunnel generates a **new URL each time you restart `.\run_tunnel.ps1`**. If you restart the tunnel later, update `VITE_API_BASE_URL` in Netlify and trigger a redeploy. *(For a permanent URL, you can later connect a free domain in Cloudflare Zero Trust.)*

---

## Step 4: Deploy Your Frontend to Netlify

1. Log in to [Netlify](https://app.netlify.com) and click **Add new site → Import an existing project**.
2. Choose **GitHub** and select your repository `klh-academic-rules-assistant`.
3. Select branch: **`deploy/netlify-cloudflare`** (or merge it into `main` first).
4. Netlify auto-reads `netlify.toml`, so verify these values:
   - **Base directory:** `frontend`
   - **Build command:** `npm run build`
   - **Publish directory:** `dist`
5. Click **Add environment variables → New variable**:
   - **Key:** `VITE_API_BASE_URL`
   - **Value:** `https://example-words-here.trycloudflare.com` *(your exact Cloudflare Tunnel URL from Step 3, no trailing slash)*
6. Click **Deploy site**!

---

## Step 5: Lock Down CORS to Your Exact Netlify URL (Best Security)

Once Netlify gives you your live URL (e.g., `https://klh-rules-assistant.netlify.app`), update `backend/.env`:

```env
CORS_ORIGINS=https://klh-rules-assistant.netlify.app,http://localhost:5173
CORS_ORIGIN_REGEX=
```
Then restart `.\run_backend.ps1` so **only your exact Netlify domain** (plus local dev) can call your backend APIs!

---

## Step 6: Live Verification Checklist

Test every item on your live `https://<your-site>.netlify.app` URL (both desktop & mobile):

- [ ] Site loads cleanly with zero console errors or mixed-content warnings
- [ ] Sidebar shows **Knowledge Base: Ready** and **LLM Engine: ollama · gemma4:latest**
- [ ] Ask a real question (e.g. *"What is the minimum attendance requirement?"*) — verify live streaming answer + citations + page numbers
- [ ] Click a **Page N** button — verify the real rendered PDF page image loads over HTTPS
- [ ] Ask a follow-up question (*"What if I have less than that?"*) — verify contextual rewrite
- [ ] Ask an off-topic question — verify exact unavailable refusal message
- [ ] Open **Admin Dashboard** — verify document library displays all indexed PDFs and uploads work (with `ADMIN_API_KEY` if set)
- [ ] Test **Single Doc** vs **All Docs** selector
