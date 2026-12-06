import type { Bench, Run } from '../api/types'
import { fmtGBs, fmtMs, fmtX, gbps, REC_BYTES_AOS, REC_BYTES_SOA, WORKLOAD_N } from '../lib/format'
import { verifierScore } from '../lib/trust'
import { Badge, Card, Mono } from './ui/ui'

const ROWS = [
  { key: 'BM_Baseline_AoS', label: 'Baseline AoS', bytes: REC_BYTES_AOS, sp: false },
  { key: 'BM_Candidate_OneShot', label: 'One-Shot (incl. AoS→SoA conversion)', bytes: REC_BYTES_AOS, sp: true },
  { key: 'BM_Candidate_KernelOnly', label: 'Kernel-Only (SoA pre-converted)', bytes: REC_BYTES_SOA, sp: true },
]

export function BenchmarkTable({ run, bench, mode, workload, source }: {
  run: Run | null; bench: Bench | null; mode: 1 | 2 | undefined; workload: string; source: string
}) {
  const n = WORKLOAD_N[workload]
  const med = bench?.ok ? bench.median_ms : undefined
  const score = verifierScore(run)
  const base = med?.BM_Baseline_AoS
  const verified = run?.outcome === 'verified' && !!score && score.pass === score.total
  return (
    <Card title="Reproducible Benchmark" right={<span className="font-mono text-xs text-body">{source}</span>}>
      {mode === 2 ? (
        <p className="text-sm text-warn">Live timing disabled: selected target is not this host (Mode 2). No numbers are fabricated.</p>
      ) : !med ? (
        <p className="text-sm text-mute">{bench && !bench.ok ? `Benchmark failed: ${bench.error ?? 'unknown error'}` : 'No benchmark data yet.'}</p>
      ) : (
        <div className="scroll-contain overflow-x-auto">
          <table className="w-full min-w-[34rem] text-left text-sm">
            <caption className="sr-only">Median benchmark results by variant</caption>
            <thead className="eyebrow"><tr>
              <th scope="col" className="py-2 pr-4 font-normal">Variant</th><th scope="col" className="pr-4 text-right font-normal">Median</th>
              <th scope="col" className="pr-4 text-right font-normal">Speedup</th>
              <th scope="col" className="pr-4 text-right font-normal" title={`GB/s = n × bytes-per-record / median. AoS: ${REC_BYTES_AOS} B/rec; SoA: ${REC_BYTES_SOA} B/rec`}>GB/s</th>
              <th scope="col" className="font-normal">Verifier</th>
            </tr></thead>
            <tbody>
              {ROWS.map((r) => {
                const ms = med[r.key]
                const sp = r.sp && base && ms ? base / ms : null
                return (
                  <tr key={r.key} className="border-t border-line">
                    <th scope="row" className="py-2.5 pr-4 font-normal">{r.label}</th>
                    <td className="pr-4 text-right"><Mono>{fmtMs(ms)}</Mono></td>
                    <td className="pr-4 text-right"><Mono className={sp && sp > 1 && verified ? 'font-semibold text-pass' : ''}>{r.sp ? fmtX(sp) : '1.00x'}</Mono></td>
                    <td className="pr-4 text-right"><Mono>{fmtGBs(gbps(n, r.bytes, ms))}</Mono></td>
                    <td>{r.sp ? (score ? <Badge tone={score.pass === score.total ? 'pass' : 'bad'}>{score.pass}/{score.total}</Badge> : <span className="text-mute">—</span>) : <span className="text-mute">reference</span>}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
          <p className="mt-2 text-xs text-mute">
            Median of Google Benchmark repetitions · <Mono>{n ? `${n.toLocaleString('en-US')} records` : '—'}</Mono> · GB/s uses {REC_BYTES_AOS} B/record (AoS) and {REC_BYTES_SOA} B/record (SoA).
          </p>
        </div>
      )}
    </Card>
  )
}
