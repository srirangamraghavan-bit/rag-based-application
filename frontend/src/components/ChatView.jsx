import React, { useEffect, useRef, useState } from 'react'
import { FileText, GraduationCap, Layers, Menu, RotateCcw, Send } from 'lucide-react'
import LandingHero from './LandingHero'
import MessageBubble from './MessageBubble'

export default function ChatView({
  messages,
  loading,
  welcomeMessage,
  suggestions,
  onSendMessage,
  onClearChat,
  onOpenPage,
  health,
  onOpenAdmin,
  onOpenMobileMenu,
  searchMode,
  onChangeSearchMode,
  selectedDocument,
  onChangeSelectedDocument,
}) {
  const [input, setInput] = useState('')
  const bottomRef = useRef(null)
  const textareaRef = useRef(null)
  const indexedDocs = (health?.documents || []).filter((d) => d.status === 'indexed')

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, loading])

  const submit = (text) => {
    const trimmed = (text ?? input).trim()
    if (!trimmed || loading) return
    onSendMessage(trimmed)
    setInput('')
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto'
    }
  }

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      submit()
    }
  }

  const activeDocObj = indexedDocs.find(
    (d) => d.doc_id === selectedDocument || d.filename === selectedDocument,
  )

  return (
    <div className="flex h-full flex-col">
      {/* Top Bar */}
      <header className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 bg-white px-4 py-3 sm:px-6">
        <div className="flex items-center gap-3 min-w-0">
          <button
            onClick={onOpenMobileMenu}
            className="rounded-lg p-1.5 text-slate-600 hover:bg-slate-100 lg:hidden"
            aria-label="Open menu"
          >
            <Menu className="h-5 w-5" />
          </button>
          <div className="min-w-0">
            <h2 className="truncate text-sm sm:text-base font-bold text-klh-navy">
              KLH University — Academic Rules Assistant
            </h2>
            <p className="truncate text-[11px] text-slate-500">
              {health?.knowledge_base_ready
                ? searchMode === 'selected' && activeDocObj
                  ? `Searching exclusively in ${activeDocObj.filename} · ${activeDocObj.pages} pages · ${activeDocObj.chunks_count} chunks`
                  : `Searching across ${indexedDocs.length || health.documents_count || 1} indexed PDF(s) · ${health.total_pages} pages · ${health.total_tables} tables`
                : 'Upload one or more PDF documents in Admin Dashboard to start querying'}
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2 shrink-0">
          {indexedDocs.length > 0 && (
            <div className="flex items-center gap-1.5 rounded-xl border border-slate-200 bg-slate-50 p-1">
              <button
                onClick={() => onChangeSearchMode('all')}
                className={`inline-flex items-center gap-1 rounded-lg px-2.5 py-1 text-[11px] font-semibold transition-colors ${
                  searchMode === 'all'
                    ? 'bg-klh-navy text-white shadow-xs'
                    : 'text-slate-600 hover:text-klh-navy'
                }`}
                title="Search across all indexed documents"
              >
                <Layers className="h-3 w-3" />
                <span>All Docs ({indexedDocs.length})</span>
              </button>
              <button
                onClick={() => {
                  onChangeSearchMode('selected')
                  if (!selectedDocument && indexedDocs[0]) {
                    onChangeSelectedDocument(indexedDocs[0].doc_id || indexedDocs[0].filename)
                  }
                }}
                className={`inline-flex items-center gap-1 rounded-lg px-2.5 py-1 text-[11px] font-semibold transition-colors ${
                  searchMode === 'selected'
                    ? 'bg-klh-crimson text-white shadow-xs'
                    : 'text-slate-600 hover:text-klh-crimson'
                }`}
                title="Search exclusively inside one selected document"
              >
                <FileText className="h-3 w-3" />
                <span>Single Doc</span>
              </button>
              {searchMode === 'selected' && (
                <select
                  value={selectedDocument || ''}
                  onChange={(e) => onChangeSelectedDocument(e.target.value)}
                  className="max-w-[200px] rounded-lg border border-slate-200 bg-white px-2 py-1 text-[11px] font-medium text-slate-700 focus:border-klh-crimson focus:outline-none"
                  aria-label="Select document to query"
                >
                  {indexedDocs.map((doc) => (
                    <option key={doc.doc_id || doc.filename} value={doc.doc_id || doc.filename}>
                      {doc.filename} ({doc.pages}p)
                    </option>
                  ))}
                </select>
              )}
            </div>
          )}

          {messages.length > 0 && (
            <button
              onClick={onClearChat}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-600 hover:bg-slate-50 hover:text-klh-crimson transition-colors"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              <span className="hidden sm:inline">Clear Chat</span>
            </button>
          )}
        </div>
      </header>

      {/* Scrollable Chat Body */}
      <div className="flex-1 overflow-y-auto px-4 py-5 sm:px-6">
        {messages.length === 0 ? (
          <LandingHero
            welcomeMessage={welcomeMessage}
            suggestions={suggestions}
            onAskSuggestion={submit}
            health={health}
            onOpenAdmin={onOpenAdmin}
          />
        ) : (
          <div className="mx-auto max-w-3xl space-y-5">
            {messages.map((msg, idx) => (
              <MessageBubble key={idx} message={msg} onOpenPage={onOpenPage} />
            ))}

            {loading && !messages[messages.length - 1]?.isStreaming && (
              <div className="flex items-start gap-3">
                <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-gradient-to-br from-klh-crimson to-red-700 text-white shadow-sm">
                  <GraduationCap className="h-4 w-4" />
                </div>
                <div className="rounded-2xl rounded-tl-sm border border-slate-200 bg-white px-4 py-3.5 shadow-card">
                  <div className="flex items-center gap-2 text-xs text-slate-500">
                    <span>Searching official regulations & generating grounded answer</span>
                    <span className="flex gap-1">
                      <span className="typing-dot h-1.5 w-1.5 rounded-full bg-klh-crimson" />
                      <span className="typing-dot h-1.5 w-1.5 rounded-full bg-klh-crimson" />
                      <span className="typing-dot h-1.5 w-1.5 rounded-full bg-klh-crimson" />
                    </span>
                  </div>
                </div>
              </div>
            )}

            <div ref={bottomRef} />
          </div>
        )}
      </div>

      {/* Input Composer */}
      <div className="border-t border-slate-200 bg-white px-4 py-3 sm:px-6">
        <div className="mx-auto max-w-3xl">
          {!health?.knowledge_base_ready && (
            <div className="mb-2 flex items-center justify-between gap-2 rounded-xl border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-900">
              <span>
                Knowledge base is not indexed yet. Upload a PDF document in Admin Dashboard to enable Q&A.
              </span>
              <button
                onClick={onOpenAdmin}
                className="shrink-0 rounded-lg bg-amber-700 px-2.5 py-1 text-[11px] font-semibold text-white hover:bg-amber-800 transition-colors"
              >
                Upload PDF
              </button>
            </div>
          )}
          <div className="flex items-end gap-2 rounded-2xl border border-slate-300 bg-slate-50/60 p-2 focus-within:border-klh-navy focus-within:bg-white focus-within:ring-2 focus-within:ring-klh-navy/10 transition-all">
            <textarea
              ref={textareaRef}
              rows={1}
              value={input}
              disabled={!health?.knowledge_base_ready}
              onChange={(e) => {
                setInput(e.target.value)
                e.target.style.height = 'auto'
                e.target.style.height = `${Math.min(e.target.scrollHeight, 140)}px`
              }}
              onKeyDown={handleKeyDown}
              placeholder={
                health?.knowledge_base_ready
                  ? searchMode === 'selected' && activeDocObj
                    ? `Ask a question from ${activeDocObj.filename}...`
                    : 'Ask a question across your indexed PDF documents...'
                  : 'Upload and index a PDF in Admin Dashboard to start asking questions...'
              }
              className="flex-1 resize-none bg-transparent px-2 py-1.5 text-sm text-slate-800 placeholder-slate-400 focus:outline-none disabled:cursor-not-allowed disabled:opacity-60"
            />
            <button
              onClick={() => submit()}
              disabled={!input.trim() || loading || !health?.knowledge_base_ready}
              className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-klh-crimson text-white shadow-sm hover:bg-klh-crimsonDark disabled:bg-slate-300 disabled:cursor-not-allowed transition-colors"
              aria-label="Send question"
            >
              <Send className="h-4 w-4" />
            </button>
          </div>
          <p className="mt-1.5 text-center text-[11px] text-slate-400">
            {searchMode === 'selected' && activeDocObj
              ? `Answers grounded strictly in ${activeDocObj.filename} with section & page citations.`
              : `Answers grounded strictly in your indexed knowledge base with actual document, section & page citations.`}
          </p>
        </div>
      </div>
    </div>
  )
}
