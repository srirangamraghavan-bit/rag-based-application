import React, { useCallback, useEffect, useRef, useState } from 'react'
import {
  CheckCircle2,
  Cpu,
  Database,
  FileText,
  Layers,
  Loader2,
  Menu,
  RefreshCw,
  Sliders,
  Table2,
  Trash2,
  Upload,
  XCircle,
} from 'lucide-react'
import { api } from '../api/client'
import { formatBytes } from '../utils/format'

export default function AdminDashboard({ onNotify, onRefreshHealth, health, onOpenMobileMenu }) {
  const [status, setStatus] = useState(null)
  const [docs, setDocs] = useState([])
  const [selectedFileName, setSelectedFileName] = useState('')
  const [uploadPercent, setUploadPercent] = useState(0)
  const [uploading, setUploading] = useState(false)
  const [polling, setPolling] = useState(false)
  const [reindexing, setReindexing] = useState(false)
  const [dragActive, setDragActive] = useState(false)
  const [replaceExisting, setReplaceExisting] = useState(false)
  const [replaceDocId, setReplaceDocId] = useState('')
  const [adminKey, setAdminKey] = useState('')
  const [retrievalCfg, setRetrievalCfg] = useState({
    top_k: 6,
    similarity_threshold: 0.22,
    hybrid_alpha: 0.65,
    rerank_enabled: true,
  })
  const fileInputRef = useRef(null)
  const pollTimerRef = useRef(null)

  const loadData = useCallback(async () => {
    try {
      const [st, docList] = await Promise.all([api.documentsStatus(), api.adminDocuments()])
      setStatus(st)
      setDocs(docList.documents || [])
      return st
    } catch (err) {
      onNotify(err.message || 'Failed to fetch admin status.', 'error')
      return null
    }
  }, [onNotify])

  useEffect(() => {
    loadData()
    return () => {
      if (pollTimerRef.current) clearInterval(pollTimerRef.current)
    }
  }, [loadData])

  useEffect(() => {
    if (health?.retrieval_defaults) {
      setRetrievalCfg(health.retrieval_defaults)
    }
  }, [health])

  const startStatusPolling = useCallback(
    (filename) => {
      if (pollTimerRef.current) clearInterval(pollTimerRef.current)
      setPolling(true)
      pollTimerRef.current = setInterval(async () => {
        const st = await loadData()
        if (!st) return
        if (st.state === 'ready' || st.indexing_status === 'completed') {
          clearInterval(pollTimerRef.current)
          pollTimerRef.current = null
          setPolling(false)
          setUploading(false)
          setUploadPercent(100)
          onNotify(
            `Successfully indexed ${st.active_document || filename} (${st.total_pages} pages, ${st.total_chunks} chunks)!`,
            'success',
          )
          await onRefreshHealth()
        } else if (st.state === 'error' || st.indexing_status === 'failed') {
          clearInterval(pollTimerRef.current)
          pollTimerRef.current = null
          setPolling(false)
          setUploading(false)
          onNotify(st.error || st.message || 'PDF indexing failed.', 'error')
          await onRefreshHealth()
        }
      }, 650)
    },
    [loadData, onNotify, onRefreshHealth],
  )

  const handleUploadFile = async (file) => {
    if (!file) return
    if (!file.name.toLowerCase().endsWith('.pdf')) {
      onNotify('Please select a valid PDF file.', 'error')
      return
    }
    setSelectedFileName(file.name)
    setUploadPercent(0)
    setUploading(true)
    try {
      const res = await api.uploadPdf(file, {
        replaceExisting,
        replaceDocId,
        adminKey,
        sync: false,
        onProgress: (pct) => setUploadPercent(pct),
      })
      setReplaceDocId('')
      setUploadPercent(100)
      if (res.ingestion) {
        setStatus(res.ingestion)
        setUploading(false)
        onNotify(`Successfully indexed ${res.filename}!`, 'success')
        await Promise.all([loadData(), onRefreshHealth()])
      } else {
        onNotify(`Uploaded ${res.filename}. Automatic analysis & indexing started...`, 'info')
        startStatusPolling(res.filename)
      }
    } catch (err) {
      setUploading(false)
      setPolling(false)
      onNotify(err.message || 'PDF upload failed.', 'error')
      await loadData()
    }
  }

  const handleReindex = async (filename = null) => {
    setReindexing(true)
    try {
      const res = await api.reindex(filename, adminKey)
      setStatus(res.ingestion)
      onNotify(`Re-indexed ${res.filename} successfully.`, 'success')
      await Promise.all([loadData(), onRefreshHealth()])
    } catch (err) {
      onNotify(err.message || 'Re-indexing failed.', 'error')
    } finally {
      setReindexing(false)
    }
  }

  const handleDelete = async (filename) => {
    if (!window.confirm(`Delete "${filename}" and clear its index if active?`)) return
    try {
      await api.deleteDocument(filename, adminKey)
      onNotify(`Deleted ${filename}.`, 'info')
      await Promise.all([loadData(), onRefreshHealth()])
    } catch (err) {
      onNotify(err.message || 'Delete failed.', 'error')
    }
  }

  const handleSaveSettings = async () => {
    try {
      await api.updateSettings(retrievalCfg, adminKey)
      onNotify('Retrieval parameters updated.', 'success')
      await onRefreshHealth()
    } catch (err) {
      onNotify(err.message || 'Failed to update settings.', 'error')
    }
  }

  const isReady = status?.state === 'ready'

  return (
    <div className="flex h-full flex-col">
      {/* Top Bar */}
      <header className="flex items-center justify-between border-b border-slate-200 bg-white px-4 py-3 sm:px-6">
        <div className="flex items-center gap-3">
          <button
            onClick={onOpenMobileMenu}
            className="rounded-lg p-1.5 text-slate-600 hover:bg-slate-100 lg:hidden"
            aria-label="Open menu"
          >
            <Menu className="h-5 w-5" />
          </button>
          <div>
            <h2 className="text-base font-bold text-klh-navy">Admin Dashboard</h2>
            <p className="text-[11px] text-slate-500">
              Manage official academic PDF, vector indexing pipeline, and RAG retrieval settings
            </p>
          </div>
        </div>
        <button
          onClick={() => {
            loadData()
            onRefreshHealth()
          }}
          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
        >
          <RefreshCw className="h-3.5 w-3.5" />
          Refresh
        </button>
      </header>

      <div className="flex-1 overflow-y-auto px-4 py-6 sm:px-6">
        <div className="mx-auto max-w-5xl space-y-6">
          {/* Knowledge Base Status Banner */}
          <div
            className={`flex flex-wrap items-center justify-between gap-4 rounded-2xl border p-4 ${
              isReady
                ? 'border-emerald-200 bg-emerald-50/70 text-emerald-900'
                : status?.state === 'error'
                ? 'border-red-200 bg-red-50 text-red-900'
                : 'border-amber-200 bg-amber-50 text-amber-900'
            }`}
          >
            <div className="flex items-center gap-3">
              {isReady ? (
                <CheckCircle2 className="h-7 w-7 text-emerald-600 shrink-0" />
              ) : status?.state === 'error' ? (
                <XCircle className="h-7 w-7 text-red-600 shrink-0" />
              ) : (
                <Database className="h-7 w-7 text-amber-600 shrink-0" />
              )}
              <div>
                <div className="text-sm font-bold">
                  Knowledge Base: {isReady ? 'READY' : (status?.state || 'EMPTY').toUpperCase()}
                </div>
                <div className="text-xs opacity-85">{status?.message}</div>
              </div>
            </div>
            {status?.active_document && (
              <button
                onClick={() => handleReindex()}
                disabled={reindexing || uploading}
                className="inline-flex items-center gap-1.5 rounded-xl bg-klh-navy px-4 py-2 text-xs font-semibold text-white hover:bg-klh-navyLight disabled:opacity-50 transition-colors"
              >
                {reindexing ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <RefreshCw className="h-3.5 w-3.5" />
                )}
                Re-index Document
              </button>
            )}
          </div>

          {/* KPI Stat Cards */}
          <div className="grid grid-cols-2 gap-4 sm:grid-cols-4">
            {[
              { label: 'Indexed Pages', value: status?.total_pages ?? 0, Icon: FileText, color: 'text-klh-navy' },
              { label: 'Total Chunks', value: status?.total_chunks ?? 0, Icon: Layers, color: 'text-klh-crimson' },
              { label: 'Table Chunks', value: status?.table_chunks ?? 0, Icon: Table2, color: 'text-indigo-700' },
              { label: 'Unique Sections', value: status?.unique_sections ?? 0, Icon: Database, color: 'text-emerald-700' },
            ].map(({ label, value, Icon, color }) => (
              <div
                key={label}
                className="rounded-2xl border border-slate-200 bg-white p-4 shadow-card"
              >
                <div className="flex items-center justify-between">
                  <span className="text-xs font-medium text-slate-500">{label}</span>
                  <Icon className={`h-4 w-4 ${color}`} />
                </div>
                <div className="mt-2 text-2xl font-bold text-slate-900">{value}</div>
              </div>
            ))}
          </div>

          {/* Upload Zone + Pipeline Stages */}
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            {/* PDF Upload */}
            <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-card space-y-4">
              <div className="flex items-center justify-between gap-2">
                <h3 className="text-sm font-bold text-klh-navy">Add / Upload PDF Document</h3>
                <label className="flex items-center gap-1.5 text-xs text-slate-600">
                  <input
                    type="checkbox"
                    checked={replaceExisting}
                    onChange={(e) => setReplaceExisting(e.target.checked)}
                    className="rounded border-slate-300 text-klh-crimson focus:ring-klh-crimson"
                  />
                  Replace all existing
                </label>
              </div>
              {replaceDocId && (
                <div className="flex items-center justify-between rounded-lg border border-amber-200 bg-amber-50 px-3 py-1.5 text-[11px] text-amber-900">
                  <span>Next upload will replace selected document ID: <strong>{replaceDocId}</strong></span>
                  <button onClick={() => setReplaceDocId('')} className="font-semibold underline">Cancel</button>
                </div>
              )}

              <div
                onDragOver={(e) => {
                  e.preventDefault()
                  setDragActive(true)
                }}
                onDragLeave={() => setDragActive(false)}
                onDrop={(e) => {
                  e.preventDefault()
                  setDragActive(false)
                  handleUploadFile(e.dataTransfer.files?.[0])
                }}
                onClick={() => !uploading && fileInputRef.current?.click()}
                className={`flex flex-col items-center justify-center rounded-xl border-2 border-dashed px-6 py-10 text-center cursor-pointer transition-colors ${
                  dragActive
                    ? 'border-klh-crimson bg-klh-crimson/5'
                    : 'border-slate-300 bg-slate-50/70 hover:border-klh-navy/50'
                }`}
              >
                <input
                  ref={fileInputRef}
                  type="file"
                  accept="application/pdf,.pdf"
                  className="hidden"
                  onChange={(e) => handleUploadFile(e.target.files?.[0])}
                />
                {uploading || polling ? (
                  <>
                    <Loader2 className="h-9 w-9 animate-spin text-klh-crimson mb-2" />
                    <div className="text-sm font-semibold text-klh-navy">
                      {polling
                        ? `Analyzing & indexing ${selectedFileName || status?.active_document || 'PDF'}...`
                        : `Uploading ${selectedFileName}... (${uploadPercent}%)`}
                    </div>
                    <div className="mt-3 w-full max-w-xs overflow-hidden rounded-full bg-slate-200 h-2">
                      <div
                        className="h-full bg-klh-crimson transition-all duration-300"
                        style={{ width: `${polling ? 100 : uploadPercent}%` }}
                      />
                    </div>
                    <p className="text-xs text-slate-500 mt-2">
                      Extracting text, tables, generating BGE embeddings & updating vector store.
                    </p>
                  </>
                ) : (
                  <>
                    <div className="mb-3 flex h-12 w-12 items-center justify-center rounded-full bg-klh-navy/10 text-klh-navy">
                      <Upload className="h-6 w-6" />
                    </div>
                    <div className="text-sm font-semibold text-slate-800">
                      Drop any valid <span className="text-klh-crimson">PDF document</span> here or click to upload
                    </div>
                    {selectedFileName && (
                      <div className="mt-1.5 rounded-full bg-slate-100 px-3 py-0.5 text-[11px] font-medium text-slate-700">
                        Selected: {selectedFileName}
                      </div>
                    )}
                    <p className="text-xs text-slate-500 mt-1">
                      Automatically extracts paragraphs, tables, headings, section numbers & pages
                    </p>
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation()
                        fileInputRef.current?.click()
                      }}
                      className="mt-3 rounded-lg bg-klh-crimson px-4 py-1.5 text-xs font-semibold text-white hover:bg-klh-crimsonDark transition-colors"
                    >
                      Upload PDF
                    </button>
                  </>
                )}
              </div>

              <div>
                <label className="block text-[11px] font-semibold text-slate-500 mb-1">
                  Admin API Key (optional — only needed if configured in backend/.env)
                </label>
                <input
                  type="password"
                  value={adminKey}
                  onChange={(e) => setAdminKey(e.target.value)}
                  placeholder="Leave blank for local hackathon demo"
                  className="w-full rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs focus:border-klh-navy focus:bg-white focus:outline-none"
                />
              </div>
            </div>

            {/* Ingestion Stage Status */}
            <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-card">
              <h3 className="text-sm font-bold text-klh-navy mb-3">
                Indexing Pipeline Status
              </h3>
              <div className="space-y-2.5">
                {(status?.stages || []).map((st) => (
                  <div
                    key={st.stage}
                    className="flex items-start justify-between gap-3 rounded-xl border border-slate-100 bg-slate-50/70 px-3 py-2"
                  >
                    <div className="flex items-start gap-2.5 min-w-0">
                      {st.status === 'completed' ? (
                        <CheckCircle2 className="h-4 w-4 text-emerald-600 shrink-0 mt-0.5" />
                      ) : st.status === 'running' ? (
                        <Loader2 className="h-4 w-4 text-klh-crimson animate-spin shrink-0 mt-0.5" />
                      ) : st.status === 'failed' ? (
                        <XCircle className="h-4 w-4 text-red-600 shrink-0 mt-0.5" />
                      ) : (
                        <div className="h-4 w-4 rounded-full border-2 border-slate-300 shrink-0 mt-0.5" />
                      )}
                      <div className="min-w-0">
                        <div className="text-xs font-semibold text-slate-800">{st.stage}</div>
                        <div className="text-[11px] text-slate-500 truncate">{st.message}</div>
                      </div>
                    </div>
                    <span className="text-[11px] font-semibold text-slate-400 shrink-0">
                      {st.progress}%
                    </span>
                  </div>
                ))}
              </div>
            </div>
          </div>

          {/* Engine Telemetry + Retrieval Controls */}
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            {/* Engine Info */}
            <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-card space-y-3">
              <h3 className="flex items-center gap-2 text-sm font-bold text-klh-navy">
                <Cpu className="h-4 w-4 text-klh-crimson" />
                Active AI & Vector Stack
              </h3>
              <dl className="divide-y divide-slate-100 text-xs">
                <div className="flex justify-between py-2 gap-3">
                  <dt className="text-slate-500">LLM Provider</dt>
                  <dd className="font-semibold text-slate-800 text-right">
                    {health?.llm?.configured
                      ? `${health.llm.provider} (${health.llm.model})`
                      : 'Not configured'}
                  </dd>
                </div>
                <div className="flex justify-between py-2 gap-3">
                  <dt className="text-slate-500">Embedding Backend</dt>
                  <dd className="font-semibold text-slate-800 text-right">
                    {status?.embedding_backend || health?.embeddings?.backend || '—'}
                  </dd>
                </div>
                <div className="flex justify-between py-2 gap-3">
                  <dt className="text-slate-500">Embedding Model</dt>
                  <dd className="font-semibold text-slate-800 text-right truncate max-w-[220px]">
                    {status?.embedding_model || health?.embeddings?.model || '—'}
                  </dd>
                </div>
                <div className="flex justify-between py-2 gap-3">
                  <dt className="text-slate-500">Vector Database</dt>
                  <dd className="font-semibold text-slate-800 text-right">
                    {status?.vector_backend || health?.vector_store?.backend || '—'}
                  </dd>
                </div>
                <div className="flex justify-between py-2 gap-3">
                  <dt className="text-slate-500">Table Extractor</dt>
                  <dd className="font-semibold text-slate-800 text-right">
                    {status?.table_extractor || 'pymupdf'}
                  </dd>
                </div>
              </dl>
              {!health?.llm?.configured && (
                <div className="rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-[11px] text-red-800">
                  {health?.llm?.message}
                </div>
              )}
            </div>

            {/* Retrieval Config */}
            <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-card space-y-4">
              <h3 className="flex items-center gap-2 text-sm font-bold text-klh-navy">
                <Sliders className="h-4 w-4 text-klh-crimson" />
                Retrieval Parameters
              </h3>

              <div className="space-y-3 text-xs">
                <div>
                  <div className="flex justify-between mb-1">
                    <span className="font-medium text-slate-700">Top-K Passages</span>
                    <span className="font-bold text-klh-navy">{retrievalCfg.top_k}</span>
                  </div>
                  <input
                    type="range"
                    min="2"
                    max="15"
                    step="1"
                    value={retrievalCfg.top_k}
                    onChange={(e) =>
                      setRetrievalCfg((c) => ({ ...c, top_k: parseInt(e.target.value, 10) }))
                    }
                    className="w-full accent-klh-crimson"
                  />
                </div>

                <div>
                  <div className="flex justify-between mb-1">
                    <span className="font-medium text-slate-700">Similarity Threshold</span>
                    <span className="font-bold text-klh-navy">
                      {Number(retrievalCfg.similarity_threshold).toFixed(2)}
                    </span>
                  </div>
                  <input
                    type="range"
                    min="0.05"
                    max="0.75"
                    step="0.01"
                    value={retrievalCfg.similarity_threshold}
                    onChange={(e) =>
                      setRetrievalCfg((c) => ({
                        ...c,
                        similarity_threshold: parseFloat(e.target.value),
                      }))
                    }
                    className="w-full accent-klh-crimson"
                  />
                </div>

                <div>
                  <div className="flex justify-between mb-1">
                    <span className="font-medium text-slate-700">
                      Semantic vs Keyword Weight (α)
                    </span>
                    <span className="font-bold text-klh-navy">
                      {Number(retrievalCfg.hybrid_alpha).toFixed(2)}
                    </span>
                  </div>
                  <input
                    type="range"
                    min="0"
                    max="1"
                    step="0.05"
                    value={retrievalCfg.hybrid_alpha}
                    onChange={(e) =>
                      setRetrievalCfg((c) => ({ ...c, hybrid_alpha: parseFloat(e.target.value) }))
                    }
                    className="w-full accent-klh-crimson"
                  />
                </div>

                <label className="flex items-center gap-2 pt-1 text-slate-700 font-medium">
                  <input
                    type="checkbox"
                    checked={retrievalCfg.rerank_enabled}
                    onChange={(e) =>
                      setRetrievalCfg((c) => ({ ...c, rerank_enabled: e.target.checked }))
                    }
                    className="rounded border-slate-300 text-klh-crimson focus:ring-klh-crimson"
                  />
                  Enable metadata & table-aware reranking
                </label>
              </div>

              <button
                onClick={handleSaveSettings}
                className="w-full rounded-xl bg-klh-crimson px-4 py-2 text-xs font-semibold text-white hover:bg-klh-crimsonDark transition-colors"
              >
                Apply Retrieval Settings
              </button>
            </div>
          </div>

          {/* Documents Table */}
          <div className="rounded-2xl border border-slate-200 bg-white shadow-card overflow-hidden">
            <div className="border-b border-slate-100 px-5 py-3.5 flex items-center justify-between">
              <h3 className="text-sm font-bold text-klh-navy">Document Library ({docs.length})</h3>
              <span className="text-[11px] text-slate-500">Multi-document knowledge base</span>
            </div>
            {docs.length === 0 ? (
              <div className="px-5 py-8 text-center text-xs text-slate-500">
                No PDFs uploaded yet. Upload any valid PDF document above to build the knowledge base.
              </div>
            ) : (
              <div className="overflow-x-auto">
                <table className="min-w-full text-left text-xs">
                  <thead className="bg-slate-50 text-slate-500 uppercase text-[10px] tracking-wider">
                    <tr>
                      <th className="px-5 py-2.5">Document</th>
                      <th className="px-3 py-2.5">Size</th>
                      <th className="px-3 py-2.5">Pages</th>
                      <th className="px-3 py-2.5">Chunks</th>
                      <th className="px-3 py-2.5">Tables</th>
                      <th className="px-3 py-2.5">Uploaded</th>
                      <th className="px-3 py-2.5">Status</th>
                      <th className="px-5 py-2.5 text-right">Actions</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {docs.map((doc) => (
                      <tr key={doc.doc_id || doc.filename} className="hover:bg-slate-50/70">
                        <td className="px-5 py-3 font-semibold text-slate-800">
                          <div>{doc.filename}</div>
                          {doc.sections_count > 0 && (
                            <div className="text-[10px] font-normal text-slate-400">
                              {doc.sections_count} section(s)
                            </div>
                          )}
                        </td>
                        <td className="px-3 py-3 text-slate-600">{formatBytes(doc.size_bytes)}</td>
                        <td className="px-3 py-3 text-slate-600">{doc.pages}</td>
                        <td className="px-3 py-3 text-slate-600">{doc.chunks_count}</td>
                        <td className="px-3 py-3 text-slate-600">{doc.tables_extracted}</td>
                        <td className="px-3 py-3 text-slate-500 whitespace-nowrap">
                          {doc.uploaded_at ? new Date(doc.uploaded_at).toLocaleDateString() : '—'}
                        </td>
                        <td className="px-3 py-3">
                          {doc.status === 'indexed' ? (
                            <span className="rounded-full bg-emerald-100 px-2 py-0.5 text-[10px] font-semibold text-emerald-700">
                              Indexed
                            </span>
                          ) : (
                            <span className="rounded-full bg-amber-100 px-2 py-0.5 text-[10px] font-semibold text-amber-700">
                              Pending
                            </span>
                          )}
                        </td>
                        <td className="px-5 py-3 text-right">
                          <div className="inline-flex items-center gap-1.5">
                            <button
                              onClick={() => {
                                setReplaceDocId(doc.doc_id || doc.filename)
                                fileInputRef.current?.click()
                              }}
                              className="rounded-lg border border-slate-200 px-2 py-1 text-[10px] font-medium text-slate-700 hover:bg-slate-100"
                              title="Replace this PDF with a new file"
                            >
                              Replace
                            </button>
                            <button
                              onClick={() => handleReindex(doc.doc_id || doc.filename)}
                              className="rounded-lg border border-slate-200 px-2 py-1 text-[11px] font-medium text-slate-700 hover:bg-slate-100"
                              title="Re-index this document"
                            >
                              <RefreshCw className="h-3 w-3" />
                            </button>
                            <button
                              onClick={() => handleDelete(doc.doc_id || doc.filename)}
                              className="rounded-lg border border-red-200 px-2 py-1 text-[11px] font-medium text-red-600 hover:bg-red-50"
                              title="Delete document and remove its vectors"
                            >
                              <Trash2 className="h-3 w-3" />
                            </button>
                          </div>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  )
}
