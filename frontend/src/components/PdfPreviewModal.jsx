import React, { useEffect, useState } from 'react'
import { ChevronLeft, ChevronRight, FileImage, FileText, Loader2, Table2, X } from 'lucide-react'
import { api } from '../api/client'
import { parseMarkdownTable } from '../utils/format'

export default function PdfPreviewModal({ pageNumber, docName, onClose, onChangePage }) {
  const [tab, setTab] = useState('image')
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  useEffect(() => {
    if (!pageNumber) return
    let active = true
    setLoading(true)
    setError('')
    api
      .getPagePreview(pageNumber, docName)
      .then((res) => {
        if (active) setData(res)
      })
      .catch((err) => {
        if (active) setError(err.message || 'Unable to load PDF page preview.')
      })
      .finally(() => {
        if (active) setLoading(false)
      })
    return () => {
      active = false
    }
  }, [pageNumber, docName])

  if (!pageNumber) return null
  const totalPages = data?.total_pages || pageNumber

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/65 p-3 sm:p-6 backdrop-blur-xs"
      onClick={onClose}
    >
      <div
        className="flex h-[88vh] w-full max-w-4xl flex-col overflow-hidden rounded-2xl bg-white shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 bg-klh-navy px-4 py-3 text-white">
          <div className="min-w-0">
            <div className="text-xs font-semibold text-klh-gold truncate">
              {data?.doc_name || 'Official Academic Regulations PDF'}
            </div>
            <div className="text-sm font-bold">
              PDF Page {pageNumber} {data?.total_pages ? `of ${data.total_pages}` : ''}
            </div>
          </div>

          <div className="flex items-center gap-2">
            {/* View Tabs */}
            <div className="flex rounded-lg bg-white/10 p-0.5 text-xs">
              <button
                onClick={() => setTab('image')}
                className={`flex items-center gap-1 rounded-md px-2.5 py-1 font-medium transition-colors ${
                  tab === 'image' ? 'bg-white text-klh-navy' : 'text-slate-200 hover:text-white'
                }`}
              >
                <FileImage className="h-3.5 w-3.5" />
                <span>PDF View</span>
              </button>
              <button
                onClick={() => setTab('text')}
                className={`flex items-center gap-1 rounded-md px-2.5 py-1 font-medium transition-colors ${
                  tab === 'text' ? 'bg-white text-klh-navy' : 'text-slate-200 hover:text-white'
                }`}
              >
                <FileText className="h-3.5 w-3.5" />
                <span>Text & Tables</span>
              </button>
            </div>

            {/* Pagination */}
            <div className="flex items-center gap-1">
              <button
                disabled={pageNumber <= 1}
                onClick={() => onChangePage(pageNumber - 1)}
                className="rounded-lg bg-white/10 p-1.5 hover:bg-white/20 disabled:opacity-40 transition-colors"
                aria-label="Previous page"
              >
                <ChevronLeft className="h-4 w-4" />
              </button>
              <button
                disabled={pageNumber >= totalPages}
                onClick={() => onChangePage(pageNumber + 1)}
                className="rounded-lg bg-white/10 p-1.5 hover:bg-white/20 disabled:opacity-40 transition-colors"
                aria-label="Next page"
              >
                <ChevronRight className="h-4 w-4" />
              </button>
            </div>

            <button
              onClick={onClose}
              className="rounded-lg p-1.5 text-slate-300 hover:bg-white/10 hover:text-white transition-colors"
              aria-label="Close preview"
            >
              <X className="h-5 w-5" />
            </button>
          </div>
        </div>

        {/* Content */}
        <div className="flex-1 overflow-y-auto bg-slate-100 p-4">
          {error ? (
            <div className="rounded-xl border border-red-200 bg-red-50 p-4 text-sm text-red-800">
              {error}
            </div>
          ) : tab === 'image' ? (
            <div className="flex justify-center">
              <img
                src={api.getPageImageUrl(pageNumber, docName || data?.doc_name || '')}
                alt={`PDF page ${pageNumber}`}
                className="max-w-full rounded-lg border border-slate-300 bg-white shadow-md"
              />
            </div>
          ) : loading ? (
            <div className="flex items-center justify-center py-16 text-slate-500">
              <Loader2 className="h-5 w-5 animate-spin mr-2" />
              Loading extracted text...
            </div>
          ) : (
            <div className="mx-auto max-w-3xl space-y-4">
              {data?.sections_on_page?.length > 0 && (
                <div className="flex flex-wrap gap-1.5">
                  {data.sections_on_page.map((sec) => (
                    <span
                      key={sec}
                      className="rounded-full bg-klh-navy/10 px-2.5 py-1 text-xs font-semibold text-klh-navy"
                    >
                      {sec}
                    </span>
                  ))}
                </div>
              )}

              <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
                <div className="mb-2 text-xs font-bold uppercase tracking-wider text-slate-400">
                  Extracted Page Text
                </div>
                <pre className="whitespace-pre-wrap font-sans text-sm leading-relaxed text-slate-700">
                  {data?.text || 'No selectable text on this page.'}
                </pre>
              </div>

              {data?.tables?.length > 0 && (
                <div className="space-y-3">
                  <div className="flex items-center gap-1.5 text-xs font-bold uppercase tracking-wider text-indigo-700">
                    <Table2 className="h-4 w-4" />
                    Extracted Tables ({data.tables.length})
                  </div>
                  {data.tables.map((t, idx) => {
                    const parsed = parseMarkdownTable(t.markdown)
                    if (!parsed) return null
                    return (
                      <div
                        key={idx}
                        className="overflow-x-auto rounded-xl border border-slate-200 bg-white p-3 shadow-xs"
                      >
                        <div className="mb-2 text-xs font-semibold text-slate-600">{t.section}</div>
                        <table className="min-w-full border-collapse text-xs">
                          <thead>
                            <tr className="bg-slate-100">
                              {parsed.headers.map((h, i) => (
                                <th
                                  key={i}
                                  className="border border-slate-200 px-2.5 py-1.5 text-left font-semibold text-slate-700"
                                >
                                  {h}
                                </th>
                              ))}
                            </tr>
                          </thead>
                          <tbody>
                            {parsed.rows.map((row, rIdx) => (
                              <tr key={rIdx} className="even:bg-slate-50">
                                {row.map((cell, cIdx) => (
                                  <td
                                    key={cIdx}
                                    className="border border-slate-200 px-2.5 py-1.5 text-slate-700"
                                  >
                                    {cell}
                                  </td>
                                ))}
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    )
                  })}
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
