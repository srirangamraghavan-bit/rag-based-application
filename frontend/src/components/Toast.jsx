import React from 'react'
import { AlertCircle, CheckCircle2, Info, X } from 'lucide-react'

const STYLES = {
  error: {
    wrap: 'bg-red-50 border-red-200 text-red-800',
    Icon: AlertCircle,
  },
  success: {
    wrap: 'bg-emerald-50 border-emerald-200 text-emerald-800',
    Icon: CheckCircle2,
  },
  info: {
    wrap: 'bg-blue-50 border-blue-200 text-blue-800',
    Icon: Info,
  },
}

export default function Toast({ toast, onClose }) {
  if (!toast) return null
  const cfg = STYLES[toast.type] || STYLES.info
  const Icon = cfg.Icon

  return (
    <div className="fixed bottom-5 right-5 z-50 max-w-sm animate-fade-in">
      <div
        className={`flex items-start gap-2.5 rounded-xl border px-4 py-3 shadow-lg ${cfg.wrap}`}
        role="alert"
      >
        <Icon className="h-4 w-4 shrink-0 mt-0.5" />
        <p className="text-sm font-medium leading-snug flex-1">{toast.message}</p>
        <button
          onClick={onClose}
          className="opacity-60 hover:opacity-100 transition-opacity"
          aria-label="Dismiss notification"
        >
          <X className="h-4 w-4" />
        </button>
      </div>
    </div>
  )
}
