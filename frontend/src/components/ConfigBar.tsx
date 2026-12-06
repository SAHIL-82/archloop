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
  const label = 'mb-1 block text-xs font-medium uppercase tracking-wider text-slate-400'
  const field = 'w-full rounded border border-line bg-bg px-3 py-2 text-sm outline-none focus:border-accent'
  return (
    <Card>
      <div className="grid gap-4 lg:grid-cols-[1fr_1fr_1fr]">
        <div>
          <label className={label} htmlFor="target">Target Processor</label>
          <select id="target" className={field} value={cfg.target_id} disabled={!sys} onChange={(e) => set('target_id', e.target.value)}>
            {sys && Object.values(sys.targets).map((t) => (
              <option key={t.id} value={t.id}>{TARGET_LABELS[t.id] ?? t.label}</option>
            ))}
          </select>
        </div>
        <div>
          <label className={label} htmlFor="workload">Workload</label>
          <select id="workload" className={field} value={cfg.workload} onChange={(e) => set('workload', e.target.value)}>
            {WORKLOAD_OPTIONS.map((o) => <option key={o.v} value={o.v}>{o.l}</option>)}
          </select>
        </div>
        <div>
          <span className={label}>Optimization Purpose</span>
          <div className="flex flex-wrap gap-2">
            {(sys ? Object.keys(sys.purposes) : Object.keys(PURPOSE_LABELS)).map((id) => (
              <button key={id} type="button" aria-pressed={cfg.purpose === id} onClick={() => set('purpose', id)}
                className={`rounded-full border px-3 py-1.5 text-sm ${cfg.purpose === id ? 'border-accent bg-accent/15 text-white' : 'border-line text-slate-300 hover:border-slate-500'}`}>
                {PURPOSE_LABELS[id] ?? id}
              </button>
            ))}
          </div>
        </div>
      </div>
      {cfg.workload === 'custom_cpp_static' && (
        <div className="mt-4">
          <label className={label} htmlFor="customcpp">
            C++ snippet <span className="font-mono normal-case tabular-nums">{new TextEncoder().encode(cfg.customCode).length}/{sys?.custom_cpp_max_bytes ?? 8192} bytes</span>
          </label>
          <textarea id="customcpp" spellCheck={false} rows={12} value={cfg.customCode} onChange={(e) => set('customCode', e.target.value)}
            className={`${field} font-mono text-xs leading-5`} />
          <p className="mt-1 text-xs text-slate-500">Compiled to assembly only (clang -S, 15 s timeout). Never linked or executed.</p>
        </div>
      )}
      <div className="mt-4 flex flex-wrap items-end gap-4">
        <div className="min-w-64 flex-1">
          <label className={label} htmlFor="constraint">
            Constraint (optional) <span className="font-mono normal-case tabular-nums">{cfg.constraint.length}/500</span>
          </label>
          <input id="constraint" className={field} maxLength={500} value={cfg.constraint}
            placeholder="e.g. keep stack usage under 64 KB" onChange={(e) => set('constraint', e.target.value)} />
        </div>
        <label className="flex cursor-pointer items-center gap-2 pb-2 text-sm text-slate-300">
          <input type="checkbox" className="accent-[#F59E0B]" checked={cfg.simulate429} onChange={(e) => set('simulate429', e.target.checked)} />
          Simulate HTTP 429
        </label>
        <button onClick={onRun} disabled={busy || !sys}
          className="rounded bg-accent px-5 py-2 text-sm font-semibold text-white hover:brightness-110 disabled:cursor-not-allowed disabled:opacity-40">
          {busy ? 'Running…' : 'Analyze & Optimize'}
        </button>
      </div>
    </Card>
  )
}
