import React from 'react'
import {
  BookOpen,
  Cpu,
  Database,
  GraduationCap,
  MessageSquare,
  Plus,
  Settings,
  Trash2,
  X,
} from 'lucide-react'

export default function Sidebar({
  activeView,
  onSelectView,
  sessions,
  activeSessionId,
  onSelectSession,
  onNewChat,
  onDeleteSession,
  health,
  isOpenMobile,
  onCloseMobile,
}) {
  const kbReady = health?.knowledge_base_ready
  const llmOk = health?.llm?.configured

  return (
    <>
      {isOpenMobile && (
        <div
          className="fixed inset-0 z-30 bg-slate-900/50 backdrop-blur-xs lg:hidden"
          onClick={onCloseMobile}
        />
      )}

      <aside
        className={`fixed inset-y-0 left-0 z-40 flex w-72 flex-col bg-klh-navy text-slate-100 transition-transform duration-200 lg:static lg:translate-x-0 ${
          isOpenMobile ? 'translate-x-0' : '-translate-x-full'
        }`}
      >
        {/* Brand Header */}
        <div className="flex items-center justify-between border-b border-white/10 px-5 py-4">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-gradient-to-br from-klh-crimson to-red-700 shadow-md ring-1 ring-white/15">
              <GraduationCap className="h-5 w-5 text-white" />
            </div>
            <div>
              <div className="text-[11px] font-semibold uppercase tracking-[0.18em] text-klh-gold">
                KLH University
              </div>
              <div className="text-sm font-semibold text-white leading-tight">
                Academic Rules AI
              </div>
            </div>
          </div>
          <button
            onClick={onCloseMobile}
            className="rounded-lg p-1 text-slate-400 hover:bg-white/10 hover:text-white lg:hidden"
            aria-label="Close sidebar"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        {/* Navigation */}
        <div className="px-3 pt-4 space-y-1">
          <button
            onClick={() => {
              onSelectView('chat')
              onCloseMobile()
            }}
            className={`flex w-full items-center gap-2.5 rounded-lg px-3 py-2.5 text-sm font-medium transition-colors ${
              activeView === 'chat'
                ? 'bg-white/15 text-white'
                : 'text-slate-300 hover:bg-white/5 hover:text-white'
            }`}
          >
            <BookOpen className="h-4 w-4 text-klh-gold" />
            <span>Rules Assistant</span>
          </button>
          <button
            onClick={() => {
              onSelectView('admin')
              onCloseMobile()
            }}
            className={`flex w-full items-center gap-2.5 rounded-lg px-3 py-2.5 text-sm font-medium transition-colors ${
              activeView === 'admin'
                ? 'bg-white/15 text-white'
                : 'text-slate-300 hover:bg-white/5 hover:text-white'
            }`}
          >
            <Settings className="h-4 w-4 text-klh-gold" />
            <span>Admin Dashboard</span>
          </button>
        </div>

        {/* New Chat Button */}
        <div className="px-3 pt-4 pb-2">
          <button
            onClick={() => {
              onNewChat()
              onSelectView('chat')
              onCloseMobile()
            }}
            className="flex w-full items-center justify-center gap-2 rounded-lg border border-white/15 bg-klh-crimson/90 px-3 py-2 text-sm font-semibold text-white shadow-sm hover:bg-klh-crimson transition-colors"
          >
            <Plus className="h-4 w-4" />
            <span>New Conversation</span>
          </button>
        </div>

        {/* Chat History */}
        <div className="flex-1 overflow-y-auto px-3 py-2">
          <div className="px-2 pb-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
            Chat History
          </div>
          {sessions.length === 0 ? (
            <p className="px-2 py-3 text-xs text-slate-500 italic">
              No conversations yet. Ask a regulation question to get started.
            </p>
          ) : (
            <div className="space-y-1">
              {sessions.map((s) => {
                const isActive = s.session_id === activeSessionId && activeView === 'chat'
                return (
                  <div
                    key={s.session_id}
                    className={`group flex items-center gap-2 rounded-lg px-2.5 py-2 text-xs cursor-pointer transition-colors ${
                      isActive
                        ? 'bg-klh-navySoft text-white'
                        : 'text-slate-300 hover:bg-white/5 hover:text-white'
                    }`}
                    onClick={() => {
                      onSelectSession(s.session_id)
                      onSelectView('chat')
                      onCloseMobile()
                    }}
                  >
                    <MessageSquare className="h-3.5 w-3.5 shrink-0 text-slate-400" />
                    <span className="flex-1 truncate font-medium">
                      {s.title || 'New Conversation'}
                    </span>
                    <button
                      onClick={(e) => {
                        e.stopPropagation()
                        onDeleteSession(s.session_id)
                      }}
                      className="opacity-0 group-hover:opacity-100 rounded p-0.5 text-slate-400 hover:text-red-300 transition-opacity"
                      title="Delete conversation"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                )
              })}
            </div>
          )}
        </div>

        {/* Live System Status Footer */}
        <div className="border-t border-white/10 p-3.5 space-y-2 bg-black/15">
          <div className="flex items-center justify-between text-xs">
            <span className="flex items-center gap-1.5 text-slate-300">
              <Database className="h-3.5 w-3.5 text-slate-400" />
              Knowledge Base
            </span>
            <span
              className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                kbReady
                  ? 'bg-emerald-500/20 text-emerald-300'
                  : 'bg-amber-500/20 text-amber-300'
              }`}
            >
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  kbReady ? 'bg-emerald-400' : 'bg-amber-400'
                }`}
              />
              {kbReady ? 'Ready' : 'Empty'}
            </span>
          </div>

          <div className="flex items-center justify-between text-xs">
            <span className="flex items-center gap-1.5 text-slate-300">
              <Cpu className="h-3.5 w-3.5 text-slate-400" />
              LLM Engine
            </span>
            <span
              className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[10px] font-semibold max-w-[140px] truncate ${
                llmOk
                  ? 'bg-emerald-500/20 text-emerald-300'
                  : 'bg-red-500/20 text-red-300'
              }`}
              title={health?.llm?.message || ''}
            >
              <span
                className={`h-1.5 w-1.5 shrink-0 rounded-full ${
                  llmOk ? 'bg-emerald-400' : 'bg-red-400'
                }`}
              />
              <span className="truncate">
                {llmOk ? `${health.llm.provider} · ${health.llm.model}` : 'Offline'}
              </span>
            </span>
          </div>

          {health?.documents_count > 0 && (
            <div className="text-[11px] text-slate-400 truncate pt-0.5">
              Library:{' '}
              <span className="text-slate-200">
                {health.documents_count} PDF{health.documents_count === 1 ? '' : 's'} · {health.total_pages || 0}p
              </span>
            </div>
          )}
        </div>
      </aside>
    </>
  )
}
