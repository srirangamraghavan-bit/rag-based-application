import React, { useCallback, useEffect, useState } from 'react'
import { api } from './api/client'
import AdminDashboard from './components/AdminDashboard'
import ChatView from './components/ChatView'
import PdfPreviewModal from './components/PdfPreviewModal'
import Sidebar from './components/Sidebar'
import Toast from './components/Toast'

export default function App() {
  const [activeView, setActiveView] = useState('chat')
  const [health, setHealth] = useState(null)
  const [welcomeMessage, setWelcomeMessage] = useState('')
  const [suggestions, setSuggestions] = useState([
    'What are the attendance requirements?',
    'What are the examination eligibility criteria?',
    'How does the grading system work?',
    'What are the promotion requirements?',
  ])

  const [sessions, setSessions] = useState([])
  const [activeSessionId, setActiveSessionId] = useState(null)
  const [messages, setMessages] = useState([])
  const [loadingChat, setLoadingChat] = useState(false)
  const [searchMode, setSearchMode] = useState('all')
  const [selectedDocument, setSelectedDocument] = useState('')

  const [previewTarget, setPreviewTarget] = useState(null)
  const [isMobileMenuOpen, setIsMobileMenuOpen] = useState(false)
  const [toast, setToast] = useState(null)

  const notify = useCallback((message, type = 'info') => {
    setToast({ message, type })
  }, [])

  useEffect(() => {
    if (!toast) return
    const timer = setTimeout(() => setToast(null), 4500)
    return () => clearTimeout(timer)
  }, [toast])

  const refreshHealth = useCallback(async () => {
    try {
      const data = await api.health()
      setHealth(data)
    } catch {
      setHealth({ knowledge_base_ready: false, llm: { configured: false, message: 'Backend unreachable' } })
    }
  }, [])

  const refreshSessions = useCallback(async () => {
    try {
      const res = await api.listSessions()
      setSessions(res.sessions || [])
    } catch {
      // Ignore quietly during initial boot
    }
  }, [])

  useEffect(() => {
    refreshHealth()
    refreshSessions()
    api
      .suggestions()
      .then((res) => {
        if (res.welcome_message) setWelcomeMessage(res.welcome_message)
        if (Array.isArray(res.suggestions) && res.suggestions.length) {
          setSuggestions(res.suggestions)
        }
      })
      .catch(() => { })
  }, [refreshHealth, refreshSessions])

  // Auto-detect when knowledge base finishes indexing without requiring page refresh
  useEffect(() => {
    if (health?.knowledge_base_ready) return undefined
    const timer = setInterval(refreshHealth, 4000)
    return () => clearInterval(timer)
  }, [health?.knowledge_base_ready, refreshHealth])

  const handleSelectSession = async (sessionId) => {
    setActiveSessionId(sessionId)
    try {
      const res = await api.getSession(sessionId)
      setMessages(res.messages || [])
    } catch (err) {
      notify(err.message || 'Failed to load chat history.', 'error')
    }
  }

  const handleNewChat = () => {
    setActiveSessionId(null)
    setMessages([])
  }

  const handleClearChat = async () => {
    if (!activeSessionId) {
      setMessages([])
      return
    }
    try {
      await api.clearSession(activeSessionId)
      setMessages([])
      await refreshSessions()
      notify('Conversation cleared.', 'info')
    } catch (err) {
      notify(err.message || 'Could not clear chat.', 'error')
    }
  }

  const handleDeleteSession = async (sessionId) => {
    try {
      await api.deleteSession(sessionId)
      if (sessionId === activeSessionId) {
        setActiveSessionId(null)
        setMessages([])
      }
      await refreshSessions()
    } catch (err) {
      notify(err.message || 'Could not delete conversation.', 'error')
    }
  }

  const handleSendMessage = async (question) => {
    if (loadingChat) return
    const streamId = `msg_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`
    const userMsg = {
      role: 'user',
      content: question,
      timestamp: new Date().toISOString(),
    }
    const placeholderAssistant = {
      id: streamId,
      role: 'assistant',
      question,
      content: '',
      answer: '',
      source: '',
      source_document: '',
      source_documents: [],
      section: '',
      pdf_page: '',
      citations: [],
      confidence: 0,
      is_grounded: true,
      is_unavailable: false,
      isStreaming: true,
      warnings: [],
      timestamp: new Date().toISOString(),
    }
    setMessages((prev) => [...prev, userMsg, placeholderAssistant])
    setLoadingChat(true)

    const patchStreamMsg = (updater) => {
      setMessages((prev) =>
        prev.map((m) => (m.id === streamId ? (typeof updater === 'function' ? updater(m) : { ...m, ...updater }) : m)),
      )
    }

    const payload = {
      question,
      session_id: activeSessionId || undefined,
      search_mode: searchMode,
      selected_document: searchMode === 'selected' ? selectedDocument || undefined : undefined,
    }

    let rawStreamText = ''
    let streamError = null
    let gotDone = false

    try {
      await api.chatStream(payload, {
        onMeta: (meta) => {
          if (!activeSessionId || activeSessionId !== meta.session_id) {
            setActiveSessionId(meta.session_id)
          }
          patchStreamMsg({
            rewritten_query: meta.rewritten_query,
            source_document: meta.source_document,
            source_documents: meta.source_documents || [],
            citations: meta.citations || [],
            confidence: meta.confidence,
            warnings: meta.warnings || [],
            search_mode: meta.search_mode,
            selected_document: meta.selected_document,
          })
        },
        onToken: (tok) => {
          rawStreamText += tok
          // Show only the answer body live while streaming (clean UX without raw label jitter)
          const cleanLive = rawStreamText
            .replace(/^\s*ANSWER\s*:\s*/i, '')
            .split(/\n\s*(?:SOURCE\s*DOCUMENT|SECTION|PAGE)\s*:/i)[0]
          patchStreamMsg({ answer: cleanLive, content: rawStreamText, isStreaming: true })
        },
        onDone: (res) => {
          gotDone = true
          if (!activeSessionId || activeSessionId !== res.session_id) {
            setActiveSessionId(res.session_id)
          }
          patchStreamMsg({
            question: res.question,
            content: res.formatted_response,
            answer: res.answer,
            source: res.source,
            source_document: res.source_document,
            source_documents: res.source_documents || [],
            section: res.section,
            pdf_page: res.pdf_page,
            search_mode: res.search_mode,
            selected_document: res.selected_document,
            citations: res.citations || [],
            rewritten_query: res.rewritten_query,
            confidence: res.confidence,
            is_grounded: res.is_grounded,
            is_unavailable: res.is_unavailable,
            warnings: res.warnings || [],
            latency_ms: res.latency_ms,
            ttft_ms: res.ttft_ms,
            isStreaming: false,
            timestamp: new Date().toISOString(),
          })
        },
        onError: (err) => {
          streamError = err
        },
      })
      if (streamError) throw streamError
      if (!gotDone) {
        // Fallback if stream closed unexpectedly without done event
        const res = await api.chat(payload)
        if (!activeSessionId || activeSessionId !== res.session_id) {
          setActiveSessionId(res.session_id)
        }
        patchStreamMsg({
          content: res.formatted_response,
          answer: res.answer,
          source: res.source,
          source_document: res.source_document,
          source_documents: res.source_documents || [],
          section: res.section,
          pdf_page: res.pdf_page,
          citations: res.citations || [],
          rewritten_query: res.rewritten_query,
          confidence: res.confidence,
          is_grounded: res.is_grounded,
          is_unavailable: res.is_unavailable,
          warnings: res.warnings || [],
          latency_ms: res.latency_ms,
          isStreaming: false,
        })
      }
      refreshSessions()
    } catch (err) {
      notify(err.message || 'Failed to get an answer from the server.', 'error')
      patchStreamMsg({
        content: err.message || 'Unable to process your question right now.',
        answer: err.message || 'Unable to process your question right now.',
        is_unavailable: true,
        isStreaming: false,
      })
    } finally {
      setLoadingChat(false)
    }
  }

  return (
    <div className="flex h-screen w-screen overflow-hidden bg-klh-slate">
      <Sidebar
        activeView={activeView}
        onSelectView={setActiveView}
        sessions={sessions}
        activeSessionId={activeSessionId}
        onSelectSession={handleSelectSession}
        onNewChat={handleNewChat}
        onDeleteSession={handleDeleteSession}
        health={health}
        isOpenMobile={isMobileMenuOpen}
        onCloseMobile={() => setIsMobileMenuOpen(false)}
      />

      <main className="flex-1 min-w-0 h-full overflow-hidden">
        {activeView === 'chat' ? (
          <ChatView
            messages={messages}
            loading={loadingChat}
            welcomeMessage={welcomeMessage}
            suggestions={suggestions}
            onSendMessage={handleSendMessage}
            onClearChat={handleClearChat}
            onOpenPage={(pg, docName = '') => setPreviewTarget({ pageNumber: pg, docName })}
            health={health}
            onOpenAdmin={() => setActiveView('admin')}
            onOpenMobileMenu={() => setIsMobileMenuOpen(true)}
            searchMode={searchMode}
            onChangeSearchMode={setSearchMode}
            selectedDocument={selectedDocument}
            onChangeSelectedDocument={setSelectedDocument}
          />
        ) : (
          <AdminDashboard
            onNotify={notify}
            onRefreshHealth={refreshHealth}
            health={health}
            onOpenMobileMenu={() => setIsMobileMenuOpen(true)}
          />
        )}
      </main>

      <PdfPreviewModal
        pageNumber={previewTarget?.pageNumber || null}
        docName={previewTarget?.docName || ''}
        onClose={() => setPreviewTarget(null)}
        onChangePage={(pg) =>
          setPreviewTarget((prev) => (prev ? { ...prev, pageNumber: pg } : { pageNumber: pg, docName: '' }))
        }
      />

      <Toast toast={toast} onClose={() => setToast(null)} />
    </div>
  )
}
