import type { SystemInfo } from '../api/types'
import { Badge } from './ui/ui'

export function Header({ sys, targetId, staticCpp, failureTotal, onOpenLog }: {
  sys: SystemInfo | null; targetId: string; staticCpp?: boolean; failureTotal: number | null; onOpenLog: () => void
}) {
  const mode = sys ? sys.target_modes[targetId] : undefined
  const h = sys?.host
  return (
    <header className="flex flex-wrap items-center justify-between gap-3 border-b border-line bg-card px-6 py-3">
      <div className="flex items-center gap-4">
        <div className="flex items-center gap-2">
          <span className="inline-block size-3 rounded-sm bg-accent" />
          <span className="text-base font-semibold tracking-tight">ArchLoop</span>
        </div>
        <div className="font-mono text-xs text-slate-400 tabular-nums">
          {h ? `Host: ${h.os} ${h.arch} · ${h.physical_cores}P/${h.logical_cores}L cores · ${h.simd} · ${h.cache_line_bytes} B cache line` : 'Host: detecting…'}
        </div>
      </div>
      <div className="flex items-center gap-3">
        {staticCpp && <Badge tone="warn">Static C++ Mode — Assembly &amp; llvm-mca Only (No Execution)</Badge>}
        {!staticCpp && mode === 1 && <Badge tone="pass">Mode 1: Native Verified + Live Benchmarks</Badge>}
        {!staticCpp && mode === 2 && <Badge tone="warn">Mode 2: Cross-Target Static Remarks — Live Timing Disabled</Badge>}
        <button onClick={onOpenLog}
          className="flex items-center gap-2 rounded border border-line bg-bg px-3 py-1.5 text-sm hover:border-accent">
          Failure Log
          <span className={`rounded px-1.5 font-mono text-xs tabular-nums ${failureTotal ? 'bg-accent text-white' : 'bg-white/10 text-slate-300'}`}>
            {failureTotal ?? '—'}
          </span>
        </button>
      </div>
    </header>
  )
}
