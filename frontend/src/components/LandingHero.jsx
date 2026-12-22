import React from 'react'
import {
  Award,
  CheckCircle2,
  ClipboardCheck,
  FileSearch,
  GraduationCap,
  ShieldCheck,
  TrendingUp,
} from 'lucide-react'

const CARD_ICONS = [ClipboardCheck, FileSearch, Award, TrendingUp, ShieldCheck, CheckCircle2]

export default function LandingHero({
  welcomeMessage,
  suggestions,
  onAskSuggestion,
  health,
  onOpenAdmin,
}) {
  const kbReady = health?.knowledge_base_ready

  return (
    <div className="mx-auto flex w-full max-w-3xl flex-col items-center justify-center px-4 py-8 sm:py-12">
      <div className="mb-4 flex h-16 w-16 items-center justify-center rounded-2xl bg-gradient-to-br from-klh-navy to-klh-navySoft text-white shadow-lg ring-4 ring-klh-crimson/10">
        <GraduationCap className="h-8 w-8 text-klh-gold" />
      </div>

      <p className="text-xs font-semibold uppercase tracking-[0.22em] text-klh-crimson">
        KLH University
      </p>
      <h1 className="mt-1.5 text-center text-2xl sm:text-3xl font-bold tracking-tight text-klh-navy">
        ACADEMIC RULES ASSISTANT
      </h1>

      <p className="mt-3 max-w-xl text-center text-sm sm:text-[15px] leading-relaxed text-slate-600">
        {welcomeMessage ||
          "Welcome to the Academic Rules Assistant. Ask any question about university academic regulations, and I'll help you find the relevant information from the official document."}
      </p>

      {/* Capability Badges */}
      <div className="mt-5 flex flex-wrap items-center justify-center gap-2 text-xs font-medium text-slate-600">
        <span className="rounded-full border border-slate-200 bg-white px-3 py-1 shadow-xs">
          RAG Verified Answers
        </span>
        <span className="rounded-full border border-slate-200 bg-white px-3 py-1 shadow-xs">
          Exact Section & Page Citations
        </span>
        <span className="rounded-full border border-slate-200 bg-white px-3 py-1 shadow-xs">
          Tables & Regulations Indexed
        </span>
        <span className="rounded-full border border-slate-200 bg-white px-3 py-1 shadow-xs">
          Contextual Follow-Ups
        </span>
      </div>

      {/* Warning if KB not loaded yet */}
      {!kbReady && (
        <div className="mt-6 w-full max-w-xl rounded-xl border border-amber-200 bg-amber-50 px-4 py-3 text-sm text-amber-900 flex items-center justify-between gap-3">
          <span>
            No PDF documents are indexed yet. Upload a PDF in the Admin Dashboard to activate Q&A.
          </span>
          <button
            onClick={onOpenAdmin}
            className="shrink-0 rounded-lg bg-amber-700 px-3 py-1.5 text-xs font-semibold text-white hover:bg-amber-800 transition-colors"
          >
            Open Admin
          </button>
        </div>
      )}

      {/* Suggested Questions Grid */}
      <div className="mt-8 w-full">
        <div className="mb-3 text-center text-xs font-semibold uppercase tracking-wider text-slate-400">
          Suggested Questions
        </div>
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
          {(suggestions || []).map((q, idx) => {
            const Icon = CARD_ICONS[idx % CARD_ICONS.length]
            return (
              <button
                key={q}
                onClick={() => onAskSuggestion(q)}
                className="group flex items-start gap-3 rounded-xl border border-slate-200 bg-white p-3.5 text-left shadow-xs transition-all hover:border-klh-crimson/40 hover:shadow-md"
              >
                <div className="mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-klh-navy/5 text-klh-navy group-hover:bg-klh-crimson/10 group-hover:text-klh-crimson transition-colors">
                  <Icon className="h-4 w-4" />
                </div>
                <span className="text-sm font-medium text-slate-700 group-hover:text-klh-navy leading-snug">
                  {q}
                </span>
              </button>
            )
          })}
        </div>
      </div>
    </div>
  )
}
