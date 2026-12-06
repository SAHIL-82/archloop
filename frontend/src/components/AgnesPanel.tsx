import type { AgnesOut } from '../api/types'
import { Card } from './ui/ui'

const List = ({ title, items }: { title: string; items: string[] }) => (
  <div>
    <h3 className="mb-1 text-xs font-semibold uppercase tracking-wider text-slate-400">{title}</h3>
    {items.length ? <ul className="list-disc space-y-0.5 pl-5 text-sm text-slate-200">{items.map((x, i) => <li key={i}>{x}</li>)}</ul>
      : <p className="text-sm text-slate-500">—</p>}
  </div>
)

export function AgnesPanel({ agnes }: { agnes: AgnesOut | null }) {
  return (
    <Card title="Agnes Diagnosis">
      {!agnes ? <p className="text-sm text-slate-500">No Agnes response in this run.</p> : (
        <div className="space-y-3">
          <div><h3 className="mb-1 text-xs font-semibold uppercase tracking-wider text-slate-400">Diagnosis</h3>
            <p className="text-sm text-slate-200">{agnes.diagnosis || '—'}</p></div>
          <div><h3 className="mb-1 text-xs font-semibold uppercase tracking-wider text-slate-400">Strategy</h3>
            <p className="text-sm text-slate-200">{agnes.strategy || '—'}</p></div>
          <List title="Hardware levers" items={agnes.hardware_levers} />
          <List title="Assumptions" items={agnes.assumptions} />
          <List title="Limitations" items={agnes.limitations} />
        </div>
      )}
    </Card>
  )
}
