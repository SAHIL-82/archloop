import { useState } from 'react'
import { Card, Mono } from '../ui/ui'
import type { CompareResp, Pipeline } from './api'

const groups = (x86: boolean) => [
  { kind: 'int', label: 'INT ALUs' },
  { kind: 'lsu', label: 'LSU Load / Store' },
  { kind: 'fp_simd', label: x86 ? 'SSE / AVX FP / SIMD' : '128-bit NEON FP / SIMD' },
]

function Bar({ label, value, max, text }: { label: string; value: number; max: number; text: string }) {
  return (
    <div className="flex items-center gap-2 text-xs">
      <span className="w-36 shrink-0 truncate font-mono text-body" title={label}>{label}</span>
      <span className="h-2 flex-1 overflow-hidden rounded-full bg-ink/10">
        <span className="block h-full rounded-full bg-accent" style={{ width: `${max ? Math.min(100, (100 * value) / max) : 0}%` }} />
      </span>
      <Mono className="w-12 shrink-0 text-right text-ink">{text}</Mono>
    </div>
  )
}

const MAX_ROWS = 32
const MAX_CYCLES = 90
const CELL = 8
const ROW = 14
const LABEL = 230

/** One row per instruction: waiting in the scheduler (faint), then executing (solid). */
function Lanes({ pipeline }: { pipeline: Pipeline }) {
  const rows = pipeline.timeline.instructions.slice(0, MAX_ROWS).map(({ seq, text }) => {
    const mine = pipeline.timeline.events.filter((e) => e.seq === seq)
    const at = (kind: string) => mine.find((e) => e.kind === kind)
    return { seq, text, renamed: at('rename')?.c, issued: at('issue')?.c, latency: at('stage_enter')?.latency ?? 1,
      stalls: mine.filter((e) => e.kind === 'stall') }
  })
  const start = Math.min(...rows.map((r) => r.renamed ?? r.issued ?? Infinity))
  if (!Number.isFinite(start)) return <p className="text-sm text-mute">No timeline events.</p>
  const x = (cycle: number) => LABEL + Math.min(MAX_CYCLES, Math.max(0, cycle - start)) * CELL
  const width = LABEL + MAX_CYCLES * CELL + 10
  const height = rows.length * ROW + 18
  return (
    <div className="scroll-contain overflow-x-auto">
      <svg width={width} height={height} role="img" aria-label="Pipeline timeline: one row per instruction, cycles left to right" className="font-mono">
        {Array.from({ length: MAX_CYCLES / 10 + 1 }, (_, i) => (
          <g key={i}>
            <line x1={LABEL + i * 10 * CELL} x2={LABEL + i * 10 * CELL} y1={12} y2={height} className="stroke-line" />
            <text x={LABEL + i * 10 * CELL} y={9} fontSize={9} textAnchor="middle" className="fill-mute">{i * 10}</text>
          </g>
        ))}
        {rows.map((r, i) => {
          const y = 16 + i * ROW
          return (
            <g key={r.seq}>
              <text x={0} y={y + 9} fontSize={10} className="fill-body">{r.text.length > 36 ? `${r.text.slice(0, 35)}…` : r.text}</text>
              {r.renamed != null && r.issued != null && r.issued > r.renamed && (
                <rect x={x(r.renamed)} y={y + 4} width={Math.max(0, x(r.issued) - x(r.renamed))} height={3} className="fill-mute" opacity={0.5} />
              )}
              {r.issued != null && (
                <rect x={x(r.issued)} y={y + 1} width={Math.max(0, x(r.issued + r.latency) - x(r.issued) - 1)} height={10} rx={2} className="fill-accent">
                  <title>{`${r.text}\nissued at cycle ${r.issued - start}, ${r.latency} cycle latency`}</title>
                </rect>
              )}
              {r.stalls.slice(0, 20).map((s, k) => (
                <circle key={k} cx={x(s.c) + CELL / 2} cy={y + 6} r={2} className="fill-warn"><title>{s.reason}</title></circle>
              ))}
            </g>
          )
        })}
      </svg>
    </div>
  )
}

export function PipelineView({ result }: { result: CompareResp }) {
  const [side, setSide] = useState<'before' | 'after'>('after')
  const p = result.pipelines[side]
  const stalls = Object.entries(p.stalls).sort((a, b) => b[1] - a[1])
  const bounds = Object.entries(p.bounds).filter(([, v]) => v > 0).sort((a, b) => b[1] - a[1])
  const roof = result.roofline?.[side]
  return (
    <Card title="Pipeline & Port Utilization" right={(
      <div className="flex gap-1">
        {(['before', 'after'] as const).map((s) => (
          <button key={s} type="button" aria-pressed={side === s} className={`btn btn-sm ${side === s ? 'btn-primary' : 'btn-secondary'}`}
            onClick={() => setSide(s)}>{s === 'before' ? 'Original' : 'Optimized'}</button>
        ))}
      </div>
    )}>
      <p className="mb-4 font-mono text-xs text-body">
        {p.cycles_per_iter} cycles / iteration · IPC {p.ipc} · {p.instructions} instructions · limit: {p.bottleneck}
        {roof && ` · ${roof.regime}`}
        {roof && roof.attainable_gflops > 0 && ` · ${roof.attainable_gflops} GFLOP/s`}
        {roof && ` · ${roof.dram_gb_per_s} GB/s DRAM`}
      </p>
      <div className="grid gap-5 lg:grid-cols-3">
        {groups(result.arch === 'x86_64').map((g) => (
          <div key={g.kind} className="space-y-1">
            <p className="eyebrow mb-1.5">{g.label}</p>
            {p.ports.filter((port) => port.kind === g.kind).map((port) => (
              <Bar key={port.id} label={port.id} value={port.pressure_pct} max={100} text={`${Math.round(port.pressure_pct)}%`} />
            ))}
          </div>
        ))}
      </div>
      <div className="mt-5 grid gap-5 lg:grid-cols-2">
        <div className="space-y-1">
          <p className="eyebrow mb-1.5">Stall breakdown (simulated cycles)</p>
          {stalls.length === 0 && <p className="text-sm text-mute">No stalls recorded.</p>}
          {stalls.map(([name, count]) => <Bar key={name} label={name} value={count} max={stalls[0][1]} text={String(count)} />)}
        </div>
        <div className="space-y-1">
          <p className="eyebrow mb-1.5">Lower bounds (cycles / iteration)</p>
          {bounds.map(([name, value]) => <Bar key={name} label={name} value={value} max={bounds[0][1]} text={value.toFixed(2)} />)}
        </div>
      </div>
      <div className="mt-5">
        <p className="eyebrow mb-1.5">Cycle-level lanes — first {MAX_CYCLES} cycles</p>
        <Lanes pipeline={p} />
      </div>
      <ul className="mt-3 list-disc pl-5 text-xs text-mute">{p.unmodeled.map((u) => <li key={u}>{u}</li>)}</ul>
    </Card>
  )
}
