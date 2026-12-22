import React, { useState } from 'react'
import { ChevronDown, ChevronUp, ExternalLink, FileText, Table2 } from 'lucide-react'
import { parseMarkdownTable } from '../utils/format'

export default function CitationCard({ citation, onOpenPage }) {
  const [expanded, setExpanded] = useState(false)
  const isTable = citation.content_type === 'table'
  const parsedTable = isTable ? parseMarkdownTable(citation.raw_markdown) : null
  const sectionLabel =
    citation.section_number && citation.section_number !== 'General'
      ? `Section ${citation.section_number} — ${citation.section_title}`
      : citation.section_title || 'Academic Regulations'

  return (
    <div className="rounded-xl border border-slate-200 bg-slate-50/70 transition-colors hover:border-klh-navy/25">
      <div className="flex flex-wrap items-center justify-between gap-2 px-3 py-2">
        <div className="flex items-center gap-2 min-w-0">
          <div
            className={`flex h-6 w-6 shrink-0 items-center justify-center rounded-md ${
              isTable ? 'bg-indigo-100 text-indigo-700' : 'bg-klh-navy/10 text-klh-navy'
            }`}
          >
            {isTable ? <Table2 className="h-3.5 w-3.5" /> : <FileText className="h-3.5 w-3.5" />}
          </div>
          <div className="min-w-0">
            <div className="truncate text-xs font-semibold text-slate-800">{sectionLabel}</div>
            <div className="flex flex-wrap items-center gap-1.5 text-[11px] text-slate-500">
              <span className="truncate max-w-[200px] font-medium text-klh-navy/80" title={citation.doc_name}>
                {citation.doc_name}
              </span>
              <span>· Match: {Math.round((citation.score || 0) * 100)}%</span>
              {isTable && (
                <span className="rounded bg-indigo-50 px-1.5 py-0.2 font-medium text-indigo-700">
                  Table
                </span>
              )}
            </div>
          </div>
        </div>

        <div className="flex items-center gap-1.5 shrink-0">
          <button
            onClick={() => onOpenPage(citation.page_number, citation.doc_name)}
            className="inline-flex items-center gap-1 rounded-lg bg-white border border-slate-200 px-2 py-1 text-[11px] font-semibold text-klh-crimson hover:bg-klh-crimson hover:text-white hover:border-klh-crimson transition-colors"
            title={`Preview ${citation.doc_name} page ${citation.page_number}`}
          >
            <span>Page {citation.page_number}</span>
            <ExternalLink className="h-3 w-3" />
          </button>
          <button
            onClick={() => setExpanded((v) => !v)}
            className="rounded-lg p-1 text-slate-500 hover:bg-slate-200/70 transition-colors"
            aria-label={expanded ? 'Collapse snippet' : 'Expand snippet'}
          >
            {expanded ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
          </button>
        </div>
      </div>

      {expanded && (
        <div className="border-t border-slate-200 px-3 py-2.5 bg-white rounded-b-xl">
          {parsedTable ? (
            <div className="overflow-x-auto">
              <table className="min-w-full border-collapse text-xs">
                <thead>
                  <tr className="bg-slate-100 text-slate-700">
                    {parsedTable.headers.map((h, i) => (
                      <th
                        key={i}
                        className="border border-slate-200 px-2 py-1.5 text-left font-semibold whitespace-nowrap"
                      >
                        {h}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {parsedTable.rows.map((row, rIdx) => (
                    <tr key={rIdx} className="even:bg-slate-50">
                      {row.map((cell, cIdx) => (
                        <td key={cIdx} className="border border-slate-200 px-2 py-1 text-slate-700">
                          {cell}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <p className="text-xs leading-relaxed text-slate-600 whitespace-pre-wrap">
              {citation.snippet}
            </p>
          )}
        </div>
      )}
    </div>
  )
}
