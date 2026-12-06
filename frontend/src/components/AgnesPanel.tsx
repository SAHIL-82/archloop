import type { AgnesOut } from '../api/types'
import { Card } from './ui/ui'

const List = ({ title, items }: { title: string; items: string[] }) => (
  <div>
    <h3 className="eyebrow mb-1">{title}</h3>
    {items.length ? <ul className="list-disc space-y-0.5 pl-5 text-sm text-ink">{items.map((x, i) => <li key={i}>{x}</li>)}</ul>
      : <p className="text-sm text-mute">—</p>}
  </div>
)

export function AgnesPanel({ agnes }: { agnes: AgnesOut | null }) {
  return (
    <Card title="Agnes Diagnosis">
      {!agnes ? <p className="text-sm text-mute">No Agnes response in this run.</p> : (
        <div className="space-y-4">
          <div><h3 className="eyebrow mb-1">Diagnosis</h3>
            <p className="text-sm text-ink">{agnes.diagnosis || '—'}</p></div>
          <div><h3 className="eyebrow mb-1">Strategy</h3>
            <p className="text-sm text-ink">{agnes.strategy || '—'}</p></div>
          <List title="Hardware levers" items={agnes.hardware_levers} />
          <List title="Assumptions" items={agnes.assumptions} />
          <List title="Limitations" items={agnes.limitations} />
        </div>
      )}
    </Card>
  )
}
