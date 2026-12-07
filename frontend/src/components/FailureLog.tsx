import { useEffect, useRef, useState } from 'react'
import { api, toApiError } from '../api/client'
import type { FailuresResp } from '../api/types'
import { downloadJson, fmtTime, fmtUsd } from '../lib/format'
import { Badge, bannerFromError, ErrorBanner, type BannerInfo, Mono } from './ui/ui'

export const BASE_STAGES = ['input_validation', 'agnes_api', 'safety_gate', 'intrinsics_gate', 'candidate_compile', 'verifier', 'speed_gate', 'negative_control', 'human_reject']

export function FailureLog({ data, onClose, onRefresh }: { data: FailuresResp | null; onClose: () => void; onRefresh: () => void }) {
  const [filter, setFilter] = useState<string | null>(null)
  const [open, setOpen] = useState<number | null>(null)
  const [err, setErr] = useState<BannerInfo | null>(null)
  const closeRef = useRef<HTMLButtonElement>(null)
  const onCloseRef = useRef(onClose)
  useEffect(() => { onCloseRef.current = onClose })
  useEffect(() => {
    const prev = document.activeElement as HTMLElement | null
    closeRef.current?.focus()
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') onCloseRef.current() }
    document.addEventListener('keydown', onKey)
    return () => { document.removeEventListener('keydown', onKey); prev?.focus() }
  }, [])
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
    <div className="fixed inset-0 z-50 flex justify-end bg-scrim" onClick={onClose}>
      <aside role="dialog" aria-modal="true" aria-labelledby="failure-log-title" className="drawer surface-modal flex h-full w-full max-w-3xl flex-col border-l border-line bg-card" onClick={(e) => e.stopPropagation()}>
        <header className="flex flex-wrap items-center justify-between gap-2 border-b border-line px-5 py-3">
          <h2 id="failure-log-title" className="text-base font-semibold tracking-[-0.02em]">Failure &amp; Audit Log <Mono className="text-body">({data?.total ?? '—'})</Mono></h2>
          <div className="flex items-center gap-2">
            <button type="button" className="btn btn-secondary btn-sm" onClick={onRefresh}>Refresh</button>
            <button type="button" className="btn btn-secondary btn-sm" onClick={download}>Download JSON</button>
            <button type="button" ref={closeRef} aria-label="Close failure log" className="btn btn-ghost btn-sm" onClick={onClose}><span aria-hidden="true">✕</span></button>
          </div>
        </header>
        <div className="flex flex-wrap gap-2 border-b border-line px-5 py-3" role="group" aria-label="Filter by stage">
          <button type="button" aria-pressed={!filter} onClick={() => setFilter(null)} className={`btn btn-sm ${!filter ? 'border-accent bg-accent/15 text-ink' : 'btn-secondary'}`}>
            all <Mono>{data?.total ?? 0}</Mono>
          </button>
          {stages.map((s) => (
            <button type="button" key={s} aria-pressed={filter === s} onClick={() => setFilter(filter === s ? null : s)}
              className={`btn btn-sm font-mono text-xs ${filter === s ? 'border-accent bg-accent/15 text-ink' : 'btn-secondary'}`}>
              {s} <span className="tabular-nums text-body">{counts[s] ?? 0}</span>
            </button>
          ))}
        </div>
        <div className="scroll-contain flex-1 space-y-2 overflow-auto p-5" aria-live="polite">
          {err && <ErrorBanner info={err} onDismiss={() => setErr(null)} />}
          {!data && <p className="text-sm text-mute">Failure log not loaded (backend unreachable?).</p>}
          {data && rows.length === 0 && <p className="text-sm text-mute">No failures recorded{filter ? ` for ${filter}` : ''}.</p>}
          {rows.map((f, i) => (
            <article key={f.timestamp_utc + i} className="rounded-md border border-line bg-raised px-3.5 py-2.5">
              <button type="button" aria-expanded={open === i} className="w-full rounded-sm text-left" onClick={() => setOpen(open === i ? null : i)}>
                <div className="flex flex-wrap items-center gap-2">
                  <Badge tone={f.stage === 'human_reject' ? 'warn' : 'bad'}>{f.stage}</Badge>
                  <span className="font-mono text-xs text-body [overflow-wrap:anywhere]">{f.error_code}</span>
                  <Mono className="ml-auto text-xs text-body">{fmtTime(f.timestamp_utc)}</Mono>
                </div>
                <p className="mt-1.5 text-sm [overflow-wrap:anywhere]">{f.summary}</p>
                <p className="mt-1 font-mono text-xs text-body [overflow-wrap:anywhere]">
                  {[f.run_id && `run ${f.run_id}`, f.workload, f.target_id, f.purpose, f.attempt_number != null && `attempt ${f.attempt_number}`,
                    f.tokens_used != null && `${f.tokens_used.toLocaleString('en-US')} tok`, f.approx_cost_usd != null && fmtUsd(f.approx_cost_usd)]
                    .filter(Boolean).join(' · ')}
                </p>
              </button>
              {open === i && (
                <pre className="scroll-contain mt-2 max-h-72 overflow-auto whitespace-pre-wrap rounded bg-bg p-2.5 font-mono text-xs text-ink [overflow-wrap:anywhere]">{f.raw_details || '(no raw details)'}</pre>
              )}
            </article>
          ))}
        </div>
      </aside>
    </div>
  )
}
