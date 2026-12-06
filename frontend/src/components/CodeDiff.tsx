import { useMemo, useState } from 'react'
import { diffLines } from 'diff'
import { Check, ChevronsDownUp, ChevronsUpDown, Copy } from 'lucide-react'
import { Card } from './ui/ui'

interface Line { n: number; text: string; changed: boolean }

/** Each file keeps its own contiguous numbering: no blank filler rows are inserted to align the two panes. */
function buildPanes(a: string, b: string): { left: Line[]; right: Line[] } {
  const left: Line[] = [], right: Line[] = []
  for (const p of diffLines(a, b)) {
    const lines = p.value.replace(/\n$/, '').split('\n')
    if (p.removed) for (const t of lines) left.push({ n: left.length + 1, text: t, changed: true })
    else if (p.added) for (const t of lines) right.push({ n: right.length + 1, text: t, changed: true })
    else for (const t of lines) { left.push({ n: left.length + 1, text: t, changed: false }); right.push({ n: right.length + 1, text: t, changed: false }) }
  }
  return { left, right }
}

export const countLines = (s: string) => (s ? s.replace(/\n$/, '').split('\n').length : 0)

function Pane({ label, lines, tone, collapsed }: { label: string; lines: Line[]; tone: string; collapsed: boolean }) {
  return (
    <div className="min-w-0">
      <div className="mb-2 flex items-center justify-between gap-2 border-b border-line pb-2 font-mono text-xs text-body">
        <span className="min-w-0 truncate" title={label}>{label}</span>
        <span className="shrink-0 tabular-nums text-ink">{lines.length} lines</span>
      </div>
      <div className={`code-scroll rounded-md bg-bg font-mono text-xs leading-5 ${collapsed ? 'max-h-[32rem] overflow-auto' : 'overflow-x-auto'}`}
        tabIndex={0} role="region" aria-label={`${label} code`}>
        <table className="w-full table-fixed border-collapse">
          <colgroup><col className="w-10" /><col /></colgroup>
          <tbody>
            {lines.map((l) => (
              <tr key={l.n}>
                <td className="select-none px-1.5 text-right align-top tabular-nums text-mute" aria-hidden="true">{l.n}</td>
                <td className={`whitespace-pre-wrap break-all px-2 py-px align-top ${l.changed ? tone : ''}`}>{l.text || ' '}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}

export function CodeDiff({ baseline, candidate, candidateLabel, baselineLabel = 'baseline_kernel.hpp (read-only)', title = 'Baseline vs Candidate' }: {
  baseline: string; candidate: string; candidateLabel: string; baselineLabel?: string; title?: string
}) {
  const { left, right } = useMemo(() => buildPanes(baseline, candidate), [baseline, candidate])
  const [collapsed, setCollapsed] = useState(false) // default: full code, no vertical clipping
  const [copied, setCopied] = useState(false)
  const same = baseline === candidate

  async function copy() {
    try { await navigator.clipboard.writeText(candidate); setCopied(true); setTimeout(() => setCopied(false), 1500) } catch { /* clipboard unavailable */ }
  }

  return (
    <Card title={title} right={
      <div className="flex flex-wrap items-center gap-2">
        {same && <span className="text-xs text-warn">candidate identical to original source</span>}
        <span className="font-mono text-xs tabular-nums text-body">{left.length} lines → {right.length} lines</span>
        <button type="button" className="btn btn-secondary btn-sm" onClick={copy} aria-live="polite">
          {copied ? <Check size={14} aria-hidden="true" /> : <Copy size={14} aria-hidden="true" />}{copied ? 'Copied' : 'Copy Candidate'}
        </button>
        <button type="button" className="btn btn-secondary btn-sm" aria-expanded={!collapsed} onClick={() => setCollapsed((c) => !c)}>
          {collapsed ? <ChevronsUpDown size={14} aria-hidden="true" /> : <ChevronsDownUp size={14} aria-hidden="true" />}{collapsed ? 'Expand Full Code' : 'Collapse'}
        </button>
      </div>
    }>
      <div className="grid gap-4 md:grid-cols-2">
        <Pane label={baselineLabel} lines={left} tone="bg-accent/15" collapsed={collapsed} />
        <Pane label={candidateLabel} lines={right} tone="bg-ink/[0.07]" collapsed={collapsed} />
      </div>
    </Card>
  )
}
