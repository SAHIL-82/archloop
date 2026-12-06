import type { Remark } from '../api/types'
import { Card } from './ui/ui'

const COLOR = { vectorized: 'text-ink', missed: 'text-warn', analysis: 'text-body' } as const

function Col({ title, remarks, empty }: { title: string; remarks: Remark[] | null; empty: string }) {
  return (
    <div className="min-w-0">
      <h3 className="eyebrow mb-2">{title}</h3>
      {remarks === null ? <p className="text-sm text-mute">{empty}</p>
        : remarks.length === 0 ? <p className="text-sm text-mute">No loop-vectorize remarks emitted.</p> : (
          <ul className="scroll-contain max-h-64 space-y-1.5 overflow-auto font-mono text-xs leading-5" tabIndex={0} aria-label={`${title} remarks`}>
            {remarks.map((r, i) => (
              <li key={i} className={`${COLOR[r.kind]} [overflow-wrap:anywhere]`}>
                <span className="text-mute">{r.file}:{r.line}</span> [{r.kind}] {r.message}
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
