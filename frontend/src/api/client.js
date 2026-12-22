const API_BASE = import.meta.env.VITE_API_BASE_URL || ''

async function request(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, {
    ...options,
    headers: {
      ...(options.body instanceof FormData ? {} : { 'Content-Type': 'application/json' }),
      ...(options.headers || {}),
    },
  })

  let data = null
  const contentType = res.headers.get('content-type') || ''
  if (contentType.includes('application/json')) {
    data = await res.json()
  } else {
    const text = await res.text()
    data = { detail: text || res.statusText }
  }

  if (!res.ok) {
    const msg = data?.detail || `Request failed with HTTP ${res.status}`
    throw new Error(msg)
  }
  return data
}

function uploadWithProgress(url, formData, { headers = {}, onProgress = null } = {}) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest()
    xhr.open('POST', url, true)
    Object.entries(headers).forEach(([k, v]) => {
      if (v) xhr.setRequestHeader(k, v)
    })

    if (xhr.upload && typeof onProgress === 'function') {
      xhr.upload.onprogress = (evt) => {
        if (evt.lengthComputable) {
          onProgress(Math.round((evt.loaded / evt.total) * 100))
        }
      }
    }

    xhr.onload = () => {
      let data = null
      try {
        data = JSON.parse(xhr.responseText || '{}')
      } catch {
        data = { detail: xhr.responseText || xhr.statusText }
      }
      if (xhr.status >= 200 && xhr.status < 300) {
        resolve(data)
      } else {
        reject(new Error(data?.detail || `Upload failed with HTTP ${xhr.status}`))
      }
    }
    xhr.onerror = () => reject(new Error('Network error while uploading PDF to backend.'))
    xhr.send(formData)
  })
}

export const api = {
  health: () => request('/api/health'),
  suggestions: () => request('/api/suggestions'),
  chat: (payload) =>
    request('/api/chat', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  chatStream: async (payload, { onMeta, onToken, onDone, onError } = {}) => {
    const res = await fetch(`${API_BASE}/api/chat/stream`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    })
    if (!res.ok || !res.body) {
      let msg = `Stream failed with HTTP ${res.status}`
      try {
        const d = await res.json()
        msg = d?.detail || msg
      } catch {}
      throw new Error(msg)
    }

    const reader = res.body.getReader()
    const decoder = new TextDecoder('utf-8')
    let buffer = ''

    while (true) {
      const { value, done } = await reader.read()
      if (done) break
      buffer += decoder.decode(value, { stream: true })
      const parts = buffer.split('\n\n')
      buffer = parts.pop() || ''

      for (const rawBlock of parts) {
        const line = rawBlock.split('\n').find((l) => l.startsWith('data:'))
        if (!line) continue
        const jsonStr = line.slice(5).trim()
        if (!jsonStr) continue
        let evt = null
        try {
          evt = JSON.parse(jsonStr)
        } catch {
          continue
        }
        if (evt.type === 'meta' && onMeta) onMeta(evt)
        else if (evt.type === 'token' && onToken) onToken(evt.content || '')
        else if (evt.type === 'done' && onDone) onDone(evt)
        else if (evt.type === 'error' && onError) onError(new Error(evt.detail || 'Streaming error'))
      }
    }
  },
  listSessions: () => request('/api/sessions'),
  getSession: (sessionId) => request(`/api/sessions/${encodeURIComponent(sessionId)}`),
  clearSession: (sessionId) =>
    request(`/api/sessions/${encodeURIComponent(sessionId)}/clear`, { method: 'POST' }),
  deleteSession: (sessionId) =>
    request(`/api/sessions/${encodeURIComponent(sessionId)}`, { method: 'DELETE' }),

  // Dynamic multi-document management endpoints
  documentsStatus: () => request('/api/documents/status'),
  adminStatus: () => request('/api/documents/status'),
  listDocuments: () => request('/api/documents'),
  adminDocuments: () => request('/api/documents'),
  uploadPdf: (
    file,
    { replaceExisting = false, replaceDocId = '', adminKey = '', sync = false, onProgress = null } = {},
  ) => {
    const form = new FormData()
    form.append('file', file)
    const params = new URLSearchParams({
      replace_existing: replaceExisting ? 'true' : 'false',
      sync: sync ? 'true' : 'false',
    })
    if (replaceDocId) params.set('replace_doc_id', replaceDocId)
    return uploadWithProgress(`${API_BASE}/api/documents/upload?${params.toString()}`, form, {
      headers: adminKey ? { 'X-Admin-Key': adminKey } : {},
      onProgress,
    })
  },
  reindex: (docId = null, adminKey = '') => {
    const url = docId
      ? `/api/documents/${encodeURIComponent(docId)}/reindex`
      : '/api/admin/reindex'
    return request(url, {
      method: 'POST',
      headers: adminKey ? { 'X-Admin-Key': adminKey } : {},
    })
  },
  deleteDocument: (docId, adminKey = '') =>
    request(`/api/documents/${encodeURIComponent(docId)}`, {
      method: 'DELETE',
      headers: adminKey ? { 'X-Admin-Key': adminKey } : {},
    }),
  updateSettings: (settings, adminKey = '') =>
    request('/api/admin/settings', {
      method: 'PATCH',
      body: JSON.stringify(settings),
      headers: adminKey ? { 'X-Admin-Key': adminKey } : {},
    }),

  getPagePreview: (pageNumber, docName = '') => {
    const qs = docName ? `?doc=${encodeURIComponent(docName)}` : ''
    return request(`/api/document/page/${pageNumber}${qs}`)
  },
  getPageImageUrl: (pageNumber, docName = '') => {
    const qs = docName ? `?doc=${encodeURIComponent(docName)}` : ''
    return `${API_BASE}/api/document/page/${pageNumber}/image${qs}`
  },
}
