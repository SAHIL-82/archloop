import { useMemo } from 'react'
import { diffLines } from 'diff'
import { Card } from './ui/ui'

interface Row { l?: string; r?: string; ln?: number; rn?: number; kind: 'same' | 'del' | 'add' | 'chg' }

function buildRows(a: string, b: string): Row[] {
  const rows: Row[] = []
  let ln = 1
  let rn = 1
  const parts = diffLines(a, b)
  for (let i = 0; i < parts.length; i++) {
    const p = parts[i]
    const lines = p.value.replace(/\n$/, '').split('\n')
    if (!p.added && !p.removed) {
      for (const t of lines) rows.push({ l: t, r: t, ln: ln++, rn: rn++, kind: 'same' })
    } else if (p.removed) {
      const next = parts[i + 1]
      const addLines = next?.added ? next.value.replace(/\n$/, '').split('\n') : []
      const n = Math.max(lines.length, addLines.length)
      for (let k = 0; k < n; k++) {
        rows.push({
          l: lines[k], r: addLines[k],
          ln: k < lines.length ? ln++ : undefined, rn: k < addLines.length ? rn++ : undefined,
          kind: lines[k] !== undefined && addLines[k] !== undefined ? 'chg' : lines[k] !== undefined ? 'del' : 'add',
        })
      }
      if (next?.added) i++
    } else {
      for (const t of lines) rows.push({ r: t, rn: rn++, kind: 'add' })
    }
  }
  return rows
}

const cell = 'whitespace-pre px-2 py-px'
export function CodeDiff({ baseline, candidate, candidateLabel, baselineLabel = 'baseline_kernel.hpp (read-only)', title = 'Baseline vs Candidate' }: {
  baseline: string; candidate: string; candidateLabel: string; baselineLabel?: string; title?: string
}) {
  const rows = useMemo(() => buildRows(baseline, candidate), [baseline, candidate])
  const same = baseline === candidate
  return (
    <Card title={title} right={same ? <span className="text-xs text-warn">candidate identical to original source</span> : undefined}>
      <div className="grid grid-cols-2 border-b border-line pb-1 text-xs text-slate-400">
        <span>{baselineLabel}</span><span>{candidateLabel}</span>
      </div>
      <div className="max-h-[28rem] overflow-auto font-mono text-xs leading-5">
        <table className="w-full table-fixed border-collapse">
          <colgroup><col className="w-9" /><col /><col className="w-9" /><col /></colgroup>
          <tbody>
            {rows.map((r, i) => (
              <tr key={i}>
                <td className="select-none px-1 text-right text-slate-600">{r.ln}</td>
                <td className={`${cell} ${r.kind === 'del' || r.kind === 'chg' ? 'bg-accent/15' : ''}`}>{r.l ?? ''}</td>
                <td className="select-none px-1 text-right text-slate-600">{r.rn}</td>
                <td className={`${cell} ${r.kind === 'add' || r.kind === 'chg' ? 'bg-pass/10' : ''}`}>{r.r ?? ''}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Card>
  )
}
