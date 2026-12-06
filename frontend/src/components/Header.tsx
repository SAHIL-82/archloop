import type { SystemInfo } from '../api/types'
import { Badge } from './ui/ui'

export function Header({ sys, targetId, staticCpp, failureTotal, onOpenLog }: {
  sys: SystemInfo | null; targetId: string; staticCpp?: boolean; failureTotal: number | null; onOpenLog: () => void
}) {
  const mode = sys ? sys.target_modes[targetId] : undefined
  const h = sys?.host
  return (
    <header className="sticky top-0 z-30 border-b border-line bg-bg/95 backdrop-blur">
      <div className="mx-auto flex max-w-[1400px] flex-wrap items-center justify-between gap-x-6 gap-y-2 px-6 py-3">
        <div className="flex min-w-0 flex-wrap items-center gap-x-5 gap-y-1">
          <h1 className="flex items-center gap-2 text-base font-semibold tracking-[-0.02em]" translate="no">
            <span aria-hidden="true" className="inline-block size-3 rounded-sm bg-accent" />
            ArchLoop
          </h1>
          <p className="min-w-0 font-mono text-xs text-body tabular-nums">
            {h ? `Host: ${h.os} ${h.arch} · ${h.physical_cores}P/${h.logical_cores}L cores · ${h.simd} · ${h.cache_line_bytes} B cache line` : 'Host: detecting…'}
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-3">
          {staticCpp && <Badge tone="warn">Static C++ Mode — Assembly &amp; llvm-mca Only (No Execution)</Badge>}
          {!staticCpp && mode === 1 && <Badge tone="neutral">Mode 1: Native Run + Live Benchmarks</Badge>}
          {!staticCpp && mode === 2 && <Badge tone="warn">Mode 2: Cross-Target Static Remarks — Live Timing Disabled</Badge>}
          <button type="button" onClick={onOpenLog} className="btn btn-secondary">
            Failure Log
            <span className={`rounded px-1.5 font-mono text-xs tabular-nums ${failureTotal ? 'bg-accent text-white' : 'bg-white/10 text-body'}`}>
              {failureTotal ?? '—'}
            </span>
          </button>
        </div>
      </div>
    </header>
  )
}
