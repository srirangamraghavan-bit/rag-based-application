export function formatBytes(bytes) {
  if (!bytes || bytes === 0) return '0 B'
  const units = ['B', 'KB', 'MB', 'GB']
  const i = Math.min(units.length - 1, Math.floor(Math.log(bytes) / Math.log(1024)))
  return `${(bytes / Math.pow(1024, i)).toFixed(i === 0 ? 0 : 1)} ${units[i]}`
}

export function formatTime(iso) {
  if (!iso) return ''
  try {
    return new Date(iso).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
  } catch {
    return ''
  }
}

export function confidenceBadge(score) {
  const pct = Math.round((score || 0) * 100)
  if (pct >= 62) {
    return { label: `High ${pct}%`, classes: 'bg-emerald-50 text-emerald-700 border-emerald-200' }
  }
  if (pct >= 38) {
    return { label: `Medium ${pct}%`, classes: 'bg-amber-50 text-amber-700 border-amber-200' }
  }
  return { label: `Low ${pct}%`, classes: 'bg-slate-100 text-slate-600 border-slate-200' }
}

export function parseMarkdownTable(md) {
  if (!md) return null
  const lines = md
    .trim()
    .split('\n')
    .map((l) => l.trim())
    .filter((l) => l.startsWith('|'))
  if (lines.length < 2) return null

  const splitRow = (line) =>
    line
      .replace(/^\|/, '')
      .replace(/\|$/, '')
      .split('|')
      .map((cell) => cell.trim())

  const headers = splitRow(lines[0])
  const bodyStart = lines[1].includes('---') ? 2 : 1
  const rows = lines.slice(bodyStart).map(splitRow)
  return { headers, rows }
}
