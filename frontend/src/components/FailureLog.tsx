import { useState } from 'react'
import { api, toApiError } from '../api/client'
import type { FailuresResp } from '../api/types'
import { downloadJson, fmtTime, fmtUsd } from '../lib/format'
import { Badge, bannerFromError, ErrorBanner, type BannerInfo, Mono } from './ui/ui'

export const BASE_STAGES = ['input_validation', 'agnes_api', 'intrinsics_gate', 'candidate_compile', 'verifier', 'speed_gate', 'negative_control', 'human_reject']

export function FailureLog({ data, onClose, onRefresh }: { data: FailuresResp | null; onClose: () => void; onRefresh: () => void }) {
  const [filter, setFilter] = useState<string | null>(null)
  const [open, setOpen] = useState<number | null>(null)
  const [err, setErr] = useState<BannerInfo | null>(null)
  const counts = data?.counts_by_stage ?? {}
  const stages = [...BASE_STAGES, ...Object.keys(counts).filter((s) => !BASE_STAGES.includes(s))]
  const rows = (data?.failures ?? []).filter((f) => !filter || f.stage === filter)

  async function download() {
    try {
      downloadJson('archloop_failures.json', await api.failuresDownload())
    } catch (e) {
      setErr(bannerFromError('Failure log download failed', toApiError(e, 'GET /api/failures')))
    }
  }

  return (
    <div className="fixed inset-0 z-50 flex justify-end bg-black/60" onClick={onClose}>
      <aside className="flex h-full w-full max-w-3xl flex-col border-l border-line bg-bg" onClick={(e) => e.stopPropagation()}>
        <header className="flex items-center justify-between border-b border-line px-5 py-3">
          <h2 className="text-sm font-semibold">Failure &amp; Audit Log <Mono className="text-slate-400">({data?.total ?? '—'})</Mono></h2>
          <div className="flex gap-2 text-sm">
            <button className="rounded border border-line px-3 py-1 hover:border-slate-500" onClick={onRefresh}>Refresh</button>
            <button className="rounded border border-line px-3 py-1 hover:border-accent" onClick={download}>Download Failure Log (JSON)</button>
            <button aria-label="Close" className="px-2 text-slate-400 hover:text-white" onClick={onClose}>✕</button>
          </div>
        </header>
        <div className="flex flex-wrap gap-2 border-b border-line px-5 py-3">
          <button onClick={() => setFilter(null)} className={`rounded-full border px-3 py-1 text-xs ${!filter ? 'border-accent bg-accent/15' : 'border-line text-slate-300'}`}>
            all <Mono>{data?.total ?? 0}</Mono>
          </button>
          {stages.map((s) => (
            <button key={s} onClick={() => setFilter(filter === s ? null : s)}
              className={`rounded-full border px-3 py-1 font-mono text-xs ${filter === s ? 'border-accent bg-accent/15' : 'border-line text-slate-300'}`}>
              {s} <span className="tabular-nums text-slate-400">{counts[s] ?? 0}</span>
            </button>
          ))}
        </div>
        <div className="flex-1 space-y-2 overflow-auto p-5">
          {err && <ErrorBanner info={err} onDismiss={() => setErr(null)} />}
          {!data && <p className="text-sm text-slate-500">Failure log not loaded (backend unreachable?).</p>}
          {data && rows.length === 0 && <p className="text-sm text-slate-500">No failures recorded{filter ? ` for ${filter}` : ''}.</p>}
          {rows.map((f, i) => (
            <article key={f.timestamp_utc + i} className="rounded border border-line bg-card px-3 py-2">
              <button className="w-full text-left" onClick={() => setOpen(open === i ? null : i)}>
                <div className="flex flex-wrap items-center gap-2">
                  <Badge tone={f.stage === 'human_reject' ? 'warn' : 'bad'}>{f.stage}</Badge>
                  <span className="font-mono text-xs text-slate-400">{f.error_code}</span>
                  <Mono className="ml-auto text-xs text-slate-500">{fmtTime(f.timestamp_utc)}</Mono>
                </div>
                <p className="mt-1 text-sm">{f.summary}</p>
                <p className="mt-0.5 font-mono text-xs text-slate-500">
                  {[f.run_id && `run ${f.run_id}`, f.workload, f.target_id, f.purpose, f.attempt_number != null && `attempt ${f.attempt_number}`,
                    f.tokens_used != null && `${f.tokens_used.toLocaleString('en-US')} tok`, f.approx_cost_usd != null && fmtUsd(f.approx_cost_usd)]
                    .filter(Boolean).join(' · ')}
                </p>
              </button>
              {open === i && (
                <pre className="mt-2 max-h-72 overflow-auto whitespace-pre-wrap rounded bg-black/40 p-2 text-xs text-slate-300">{f.raw_details || '(no raw details)'}</pre>
              )}
            </article>
          ))}
        </div>
      </aside>
    </div>
  )
}
