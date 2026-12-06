import type { SystemInfo } from '../api/types'
import { Card } from './ui/ui'

export interface Config {
  target_id: string
  purpose: string
  workload: string
  constraint: string
  customCode: string
  simulate429: boolean
}

const TARGET_LABELS: Record<string, string> = {
  apple_silicon: 'Apple Silicon',
  intel_x86: 'Intel/AMD x86-64',
  snapdragon_arm: 'Snapdragon X',
  mobile_arm64: 'Mobile ARM64',
}
const PURPOSE_LABELS: Record<string, string> = {
  max_throughput: 'Max Throughput',
  low_memory_nocopy: 'Low Memory / No-Copy',
  power_single_core: 'Power / Single-Core',
}
const WORKLOAD_OPTIONS = [
  { v: 'telemetry_1m', l: 'Telemetry 1M' },
  { v: 'telemetry_3m', l: 'Telemetry 3M' },
  { v: 'telemetry_5m', l: 'Telemetry 5M' },
  { v: 'negative_control', l: 'Sequential Negative Control' },
  { v: 'custom_cpp_static', l: 'Custom C++ Snippet (Static Analysis — No Execution)' },
  { v: 'invalid_input_test', l: 'Invalid Input Test' },
]

export function ConfigBar({ sys, cfg, setCfg, busy, onRun }: {
  sys: SystemInfo | null; cfg: Config; setCfg: (c: Config) => void; busy: boolean; onRun: () => void
}) {
  const set = <K extends keyof Config>(k: K, v: Config[K]) => setCfg({ ...cfg, [k]: v })
  const label = 'eyebrow mb-1.5 block'
  const field = 'field'
  return (
    <Card>
      <div className="grid gap-5 md:grid-cols-2 xl:grid-cols-[220px_280px_minmax(0,1fr)]">
        <div>
          <label className={label} htmlFor="target">Target Processor</label>
          <select id="target" name="target" className={field} value={cfg.target_id} disabled={!sys} onChange={(e) => set('target_id', e.target.value)}>
            {sys && Object.values(sys.targets).map((t) => (
              <option key={t.id} value={t.id}>{TARGET_LABELS[t.id] ?? t.label}</option>
            ))}
          </select>
        </div>
        <div>
          <label className={label} htmlFor="workload">Workload</label>
          <select id="workload" name="workload" className={field} value={cfg.workload} onChange={(e) => set('workload', e.target.value)}>
            {WORKLOAD_OPTIONS.map((o) => <option key={o.v} value={o.v}>{o.l}</option>)}
          </select>
        </div>
        <div>
          <span className={label} id="purpose-label">Optimization Purpose</span>
          <div className="flex flex-wrap gap-2" role="group" aria-labelledby="purpose-label">
            {(sys ? Object.keys(sys.purposes) : Object.keys(PURPOSE_LABELS)).map((id) => (
              <button key={id} type="button" aria-pressed={cfg.purpose === id} onClick={() => set('purpose', id)}
                className={`btn ${cfg.purpose === id ? 'border-accent bg-accent/15 text-ink' : 'btn-secondary'}`}>
                {PURPOSE_LABELS[id] ?? id}
              </button>
            ))}
          </div>
        </div>
      </div>
      {cfg.workload === 'custom_cpp_static' && (
        <div className="mt-5">
          <label className={label} htmlFor="customcpp">
            C++ snippet <span className="font-mono normal-case tracking-normal tabular-nums">{new TextEncoder().encode(cfg.customCode).length}/{sys?.custom_cpp_max_bytes ?? 8192} bytes</span>
          </label>
          <textarea id="customcpp" name="customcpp" autoComplete="off" spellCheck={false} rows={12} value={cfg.customCode} onChange={(e) => set('customCode', e.target.value)}
            className={`${field} font-mono text-xs leading-5`} />
          <p className="mt-1.5 text-xs text-mute">Compiled to assembly only (clang -S, 15 s timeout). Never linked or executed.</p>
        </div>
      )}
      <div className="mt-5 flex flex-wrap items-end gap-x-5 gap-y-3">
        <div className="min-w-64 flex-1">
          <label className={label} htmlFor="constraint">
            Constraint (optional) <span className="font-mono normal-case tracking-normal tabular-nums">{cfg.constraint.length}/500</span>
          </label>
          <input id="constraint" className={field} maxLength={500} value={cfg.constraint}
            name="constraint" autoComplete="off" placeholder="e.g. keep stack usage under 64 KB…" onChange={(e) => set('constraint', e.target.value)} />
        </div>
        <label className="flex min-h-9 cursor-pointer items-center gap-2 text-sm text-ink">
          <input type="checkbox" name="simulate429" className="size-4 accent-warn" checked={cfg.simulate429} onChange={(e) => set('simulate429', e.target.checked)} />
          Simulate HTTP 429
        </label>
        <button type="button" id="analyze-btn" onClick={onRun} disabled={busy || !sys} className="btn btn-primary px-5">
          {busy ? 'Running…' : 'Analyze & Optimize'}
        </button>
      </div>
    </Card>
  )
}
