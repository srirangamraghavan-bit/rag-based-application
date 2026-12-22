import React from 'react'
import { AlertTriangle, BookMarked, FileText, GraduationCap, Sparkles, User } from 'lucide-react'
import CitationCard from './CitationCard'
import { confidenceBadge, formatTime } from '../utils/format'

export default function MessageBubble({ message, onOpenPage }) {
  const isUser = message.role === 'user'

  if (isUser) {
    return (
      <div className="flex justify-end gap-3">
        <div className="max-w-[85%] sm:max-w-[75%]">
          <div className="rounded-2xl rounded-tr-sm bg-klh-navy px-4 py-3 text-sm leading-relaxed text-white shadow-sm">
            {message.content}
          </div>
          {message.timestamp && (
            <div className="mt-1 text-right text-[11px] text-slate-400">
              {formatTime(message.timestamp)}
            </div>
          )}
        </div>
        <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-slate-200 text-slate-600">
          <User className="h-4 w-4" />
        </div>
      </div>
    )
  }

  const conf = message.confidence ? confidenceBadge(message.confidence) : null
  const citations = message.citations || []
  const pageNumbers = Array.from(
    new Set(
      (message.pdf_page || '')
        .split(',')
        .map((p) => parseInt(p.trim(), 10))
        .filter((n) => !Number.isNaN(n) && n > 0),
    ),
  )

  return (
    <div className="flex items-start gap-3">
      <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-gradient-to-br from-klh-crimson to-red-700 text-white shadow-sm">
        <GraduationCap className="h-4 w-4" />
      </div>

      <div className="min-w-0 flex-1 max-w-[92%] sm:max-w-[84%]">
        <div className="rounded-2xl rounded-tl-sm border border-slate-200 bg-white p-4 shadow-card space-y-3">
          {/* Header metadata badges */}
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-2">
              <span className="text-xs font-semibold text-klh-navy">
                Academic Rules Assistant
              </span>
              {conf && !message.is_unavailable && (
                <span
                  className={`rounded-full border px-2 py-0.5 text-[10px] font-semibold ${conf.classes}`}
                >
                  Confidence: {conf.label}
                </span>
              )}
              {citations.some((c) => c.content_type === 'table') && (
                <span className="rounded-full border border-indigo-200 bg-indigo-50 px-2 py-0.5 text-[10px] font-semibold text-indigo-700">
                  Table Retrieved
                </span>
              )}
            </div>
            {message.timestamp && (
              <span className="text-[11px] text-slate-400">
                {formatTime(message.timestamp)}
                {message.latency_ms ? ` · ${(message.latency_ms / 1000).toFixed(1)}s` : ''}
                {message.ttft_ms && message.latency_ms && message.ttft_ms < message.latency_ms
                  ? ` (first token ${(message.ttft_ms / 1000).toFixed(1)}s)`
                  : ''}
              </span>
            )}
          </div>

          {/* Conversational rewrite indicator */}
          {message.rewritten_query &&
            message.question &&
            message.rewritten_query.toLowerCase() !== message.question.toLowerCase() && (
              <div className="flex items-start gap-1.5 rounded-lg bg-slate-50 px-2.5 py-1.5 text-[11px] text-slate-500 border border-slate-100">
                <Sparkles className="h-3.5 w-3.5 shrink-0 mt-0.5 text-klh-gold" />
                <span>
                  Search query understood as:{' '}
                  <em className="text-slate-700 font-medium">{message.rewritten_query}</em>
                </span>
              </div>
            )}

          {/* Warnings */}
          {message.warnings && message.warnings.length > 0 && (
            <div className="flex items-start gap-2 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-800">
              <AlertTriangle className="h-3.5 w-3.5 shrink-0 mt-0.5" />
              <span>{message.warnings.join(' ')}</span>
            </div>
          )}

          {/* Unavailable State */}
          {message.is_unavailable ? (
            <div className="rounded-xl border border-slate-200 bg-slate-50 p-3.5 text-sm leading-relaxed text-slate-700">
              {message.answer || message.content}
            </div>
          ) : (
            <>
              {/* ANSWER block */}
              <div>
                <div className="mb-1 flex items-center gap-2 text-[11px] font-bold uppercase tracking-wider text-klh-crimson">
                  <span>Answer</span>
                  {message.isStreaming && (
                    <span className="inline-flex items-center gap-1 rounded-full bg-klh-crimson/10 px-2 py-0.5 text-[9px] font-semibold text-klh-crimson normal-case tracking-normal">
                      Streaming live...
                    </span>
                  )}
                </div>
                <div className="text-sm leading-relaxed text-slate-800 whitespace-pre-wrap">
                  {message.answer || message.content}
                  {message.isStreaming && (
                    <span className="ml-0.5 inline-block h-4 w-1.5 align-middle bg-klh-crimson animate-pulse" />
                  )}
                </div>
              </div>

              {/* SOURCE DOCUMENT, SECTION & PAGE structured bar */}
              {(message.source || message.source_document || pageNumbers.length > 0) && (
                <div className="grid grid-cols-1 gap-2 rounded-xl border border-slate-200/80 bg-klh-slate p-3 sm:grid-cols-4">
                  <div className="sm:col-span-1">
                    <div className="flex items-center gap-1 text-[10px] font-bold uppercase tracking-wider text-slate-500">
                      <FileText className="h-3 w-3 text-klh-navy" />
                      Source Document
                    </div>
                    <p
                      className="mt-0.5 text-xs font-semibold text-slate-800 truncate"
                      title={message.source_document || citations[0]?.doc_name || ''}
                    >
                      {message.source_document || citations[0]?.doc_name || 'N/A'}
                    </p>
                  </div>
                  <div className="sm:col-span-2">
                    <div className="flex items-center gap-1 text-[10px] font-bold uppercase tracking-wider text-slate-500">
                      <BookMarked className="h-3 w-3 text-klh-navy" />
                      Section
                    </div>
                    <p className="mt-0.5 text-xs font-semibold text-klh-navy leading-snug">
                      {message.section || message.source || 'General'}
                    </p>
                  </div>
                  <div>
                    <div className="flex items-center gap-1 text-[10px] font-bold uppercase tracking-wider text-slate-500">
                      <FileText className="h-3 w-3 text-klh-crimson" />
                      Page
                    </div>
                    <div className="mt-1 flex flex-wrap gap-1">
                      {pageNumbers.length > 0 ? (
                        pageNumbers.map((pg) => {
                          const matchCit = citations.find((c) => c.page_number === pg) || citations[0]
                          return (
                            <button
                              key={`${matchCit?.doc_name || 'doc'}-${pg}`}
                              onClick={() => onOpenPage(pg, matchCit?.doc_name || '')}
                              className="rounded-md bg-klh-crimson px-2 py-0.5 text-xs font-semibold text-white hover:bg-klh-crimsonDark transition-colors"
                              title={matchCit?.doc_name ? `Open ${matchCit.doc_name} page ${pg}` : `Open page ${pg}`}
                            >
                              Page {pg}
                            </button>
                          )
                        })
                      ) : (
                        <span className="text-xs font-semibold text-slate-700">
                          {message.pdf_page || 'N/A'}
                        </span>
                      )}
                    </div>
                  </div>
                </div>
              )}

              {/* Clickable Source Citation Cards */}
              {citations.length > 0 && (
                <div className="space-y-1.5 pt-1">
                  <div className="text-[10px] font-bold uppercase tracking-wider text-slate-400">
                    Retrieved Evidence ({citations.length})
                  </div>
                  <div className="space-y-1.5">
                    {citations.map((cit) => (
                      <CitationCard
                        key={cit.chunk_id}
                        citation={cit}
                        onOpenPage={onOpenPage}
                      />
                    ))}
                  </div>
                </div>
              )}
            </>
          )}
        </div>
      </div>
    </div>
  )
}
