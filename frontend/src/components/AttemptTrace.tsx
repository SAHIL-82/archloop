import { useState } from 'react'
import type { Run } from '../api/types'
import { fmtInt, fmtUsd } from '../lib/format'
import { Badge, Card, Mono } from './ui/ui'

export function AttemptTrace({ run }: { run: Run | null }) {
  const [open, setOpen] = useState(false)
  const [errOpen, setErrOpen] = useState<number | null>(null)
  const atts = run?.attempts ?? []
  const tokens = atts.reduce((s, a) => s + (a.usage ? a.usage.prompt_tokens + a.usage.completion_tokens : 0), 0)
  const cost = atts.reduce((s, a) => s + (a.usage?.approx_cost_usd ?? 0), 0)
  const anyUsage = atts.some((a) => a.usage)
  return (
    <Card title="Attempt / Retry Trace"
      right={<button type="button" aria-expanded={open} className="btn btn-ghost btn-sm" onClick={() => setOpen(!open)}>
        {open ? 'Collapse' : 'Expand'}</button>}>
      <div className="text-sm text-ink">
        {run ? <>
          <Mono>{atts.length}</Mono> / <Mono>{run.max_attempts}</Mono> attempts · <Mono>{anyUsage ? fmtInt(tokens) + ' tok' : '—'}</Mono> · <Mono>{anyUsage ? fmtUsd(cost) : '—'}</Mono>
        </> : 'No run yet.'}
      </div>
      {open && run && (
        <div className="mt-3 overflow-x-auto">
          <table className="w-full text-left text-xs"><caption className="sr-only">Agnes attempts</caption>
            <thead className="eyebrow"><tr>
              <th scope="col" className="py-1 pr-3 font-normal">#</th><th scope="col" className="pr-3 font-normal">Status</th><th scope="col" className="pr-3 font-normal">Model</th>
              <th scope="col" className="pr-3 text-right font-normal">Latency</th><th scope="col" className="pr-3 text-right font-normal">Tokens in/out</th>
              <th scope="col" className="pr-3 text-right font-normal">Retries</th><th scope="col" className="text-right font-normal">Cost</th>
            </tr></thead>
            <tbody>
              {atts.length === 0 && <tr><td colSpan={7} className="py-2 text-mute">No attempts were made (no AI call).</td></tr>}
              {atts.map((a, i) => (
                <tr key={i} className="border-t border-line align-top">
                  <td className="py-2 pr-3"><Mono>{a.attempt ?? i + 1}</Mono></td>
                  <td className="pr-3">
                    <Badge tone={a.status === 'verified' ? 'pass' : a.status ? 'bad' : 'neutral'}>{a.status ?? a.stage ?? '—'}</Badge>
                    {a.error && (
                      <div>
                        <button type="button" className="mt-1 text-xs underline underline-offset-2" onClick={() => setErrOpen(errOpen === i ? null : i)}>error</button>
                        {errOpen === i && <pre className="mt-1 max-h-40 max-w-md overflow-auto whitespace-pre-wrap rounded bg-black/40 p-2 text-ink">{a.error}</pre>}
                      </div>
                    )}
                  </td>
                  <td className="pr-3 font-mono">{a.usage?.model ?? '—'}</td>
                  <td className="pr-3 text-right"><Mono>{a.usage ? `${fmtInt(a.usage.latency_ms)} ms` : '—'}</Mono></td>
                  <td className="pr-3 text-right"><Mono>{a.usage ? `${fmtInt(a.usage.prompt_tokens)} / ${fmtInt(a.usage.completion_tokens)}` : '—'}</Mono></td>
                  <td className="pr-3 text-right"><Mono>{a.usage ? `${a.usage.retries}${a.usage.backoff_s.length ? ` (${a.usage.backoff_s.join(', ')} s)` : ''}` : '—'}</Mono></td>
                  <td className="text-right"><Mono>{fmtUsd(a.usage?.approx_cost_usd)}</Mono></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </Card>
  )
}
