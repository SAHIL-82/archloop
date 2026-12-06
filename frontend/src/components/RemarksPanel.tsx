import type { Remark } from '../api/types'
import { Card } from './ui/ui'

const COLOR = { vectorized: 'text-pass', missed: 'text-warn', analysis: 'text-slate-400' } as const

function Col({ title, remarks, empty }: { title: string; remarks: Remark[] | null; empty: string }) {
  return (
    <div className="min-w-0">
      <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-400">{title}</h3>
      {remarks === null ? <p className="text-sm text-slate-500">{empty}</p>
        : remarks.length === 0 ? <p className="text-sm text-slate-500">No loop-vectorize remarks emitted.</p> : (
          <ul className="max-h-64 space-y-1 overflow-auto font-mono text-xs">
            {remarks.map((r, i) => (
              <li key={i} className={COLOR[r.kind]}>
                <span className="text-slate-500">{r.file}:{r.line}</span> [{r.kind}] {r.message}
              </li>
            ))}
          </ul>
        )}
    </div>
  )
}

export function RemarksPanel({ before, after }: { before: Remark[] | null; after: Remark[] | null }) {
  return (
    <Card title="Clang Remarks — Before vs After">
      <div className="grid gap-4 md:grid-cols-2">
        <Col title="Before (baseline)" remarks={before} empty="Not collected yet." />
        <Col title="After (candidate)" remarks={after} empty="No candidate reached the remarks stage." />
      </div>
    </Card>
  )
}
