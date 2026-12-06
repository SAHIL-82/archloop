import { ArrowUpRight, ShieldCheck, Layers } from 'lucide-react'
import type { SystemInfo } from '../../api/types'
import { Badge } from '../ui/ui'
import { ProcessorDock } from './ProcessorDock'
import { OrbitStage } from './OrbitStage'
import { Watermark } from './Watermark'
import { artFor, TARGET_ORDER } from './targets'

const WORKLOADS = [
  { v: 'telemetry_1m', l: '1M' }, { v: 'telemetry_3m', l: '3M' }, { v: 'telemetry_5m', l: '5M' }, { v: 'negative_control', l: 'CTRL' },
]

export function Showcase({ sys, targetId, workload, busy, onTarget, onWorkload, onCta }: {
  sys: SystemInfo | null; targetId: string; workload: string; busy: boolean
  onTarget: (id: string) => void; onWorkload: (w: string) => void; onCta: () => void
}) {
  const ids = sys ? [...TARGET_ORDER.filter((i) => sys.targets[i]), ...Object.keys(sys.targets).filter((i) => !TARGET_ORDER.includes(i))] : TARGET_ORDER
  const t = sys?.targets[targetId]
  const art = artFor(targetId, t?.label)
  const mode = sys?.target_modes[targetId]
  const labels = Object.fromEntries(ids.map((i) => [i, sys?.targets[i]?.label ?? '']))
  const sub = targetId === 'apple_silicon'
    ? ['Hardware-native Apple Silicon (M/A-Series) ISA optimization.', 'Independently verified correct on host.']
    : ['Architecture-aware C++ optimization.', 'Verified bit-for-bit.']
  const specs: [string, string][] = t ? [['ISA', t.arch], ['SIMD', t.simd], ['CACHE LINE', `${t.cache_line_bytes} B`], ['CLASS', t.class]] : []

  return (
    <section id="showcase" aria-label="Processor showcase" className="relative flex flex-col overflow-hidden" style={{ minHeight: 'calc(100svh - 64px)' }}>
      <div aria-hidden="true" className="pointer-events-none absolute inset-0" style={{ background: `radial-gradient(60% 55% at 50% 46%, ${art.rim}22, transparent 70%)` }} />
      <Watermark text={art.watermark} />
      <div className="relative mx-auto grid w-full max-w-[1400px] flex-1 grid-cols-1 items-center gap-6 px-6 py-6 lg:grid-cols-[minmax(0,1.3fr)_auto_minmax(236px,0.7fr)] lg:gap-8">
        <div className="order-2 min-w-0 lg:order-1">
          <p className="eyebrow mb-3">Architecture-aware optimizer</p>
          <h1 className="font-black uppercase leading-[0.88] tracking-[-0.045em]" translate="no" style={{ fontSize: 'clamp(44px, 4.8vw, 80px)' }}>
            Arch<span className="text-accent">Loop</span>
          </h1>
          <p className="mt-2 font-black uppercase leading-none tracking-[-0.03em] text-body" style={{ fontSize: 'clamp(20px, 2.6vw, 38px)' }}>{art.name}</p>
          <p className="mt-4 max-w-sm text-base leading-6 text-body">{sub[0]}<br />{sub[1]}</p>
          <div className="mt-4 flex flex-wrap items-center gap-3">
            {mode === 1 && <Badge tone="neutral"><ShieldCheck size={13} aria-hidden="true" />Mode 1 · Native Verified</Badge>}
            {mode === 2 && <Badge tone="warn"><Layers size={13} aria-hidden="true" />Mode 2 · Cross-Target Static</Badge>}
            {!mode && <Badge>Detecting…</Badge>}
          </div>
          <button type="button" onClick={onCta} disabled={!sys} className="btn btn-primary mt-6 min-h-12 rounded-full px-6 text-sm font-bold tracking-wide">
            OPTIMIZE ON THIS CHIP <ArrowUpRight size={18} aria-hidden="true" />
          </button>
        </div>
        <div className="order-1 h-[clamp(360px,70vh,660px)] w-full lg:order-2 lg:w-[clamp(480px,46vw,740px)]">
          <OrbitStage ids={ids} labels={labels} active={targetId} disabled={busy} onSelect={onTarget} />
        </div>
        <div className="order-3 flex min-w-0 items-center justify-between gap-6 lg:justify-end lg:pl-4">
          <dl className="flex flex-wrap gap-x-5 gap-y-2 lg:flex-col lg:items-end lg:gap-y-3">
            {specs.map(([k, v]) => (
              <div key={k} className="flex items-center gap-2 lg:flex-row-reverse">
                <span aria-hidden="true" className="size-1.5 rounded-full bg-accent" />
                <div className="lg:text-right"><dt className="eyebrow text-[10px] leading-3">{k}</dt><dd className="whitespace-nowrap font-mono text-sm tabular-nums">{v}</dd></div>
              </div>
            ))}
          </dl>
          <div role="group" aria-label="Workload" className="flex gap-1.5 lg:flex-col">
            {WORKLOADS.map((w) => (
              <button key={w.v} type="button" aria-pressed={workload === w.v} disabled={busy} onClick={() => onWorkload(w.v)}
                className={`rounded-full border px-3 py-1 font-mono text-xs tabular-nums transition-colors disabled:opacity-50 ${workload === w.v ? 'border-accent bg-accent/15 text-ink' : 'border-line-strong bg-glass text-body hover:text-ink'}`}>
                {w.l}
              </button>
            ))}
          </div>
        </div>
      </div>
      <div className="relative mx-auto w-full max-w-[1400px] px-6 pb-6">
        <ProcessorDock sys={sys} ids={ids} active={targetId} disabled={busy} onSelect={onTarget} />
      </div>
    </section>
  )
}
