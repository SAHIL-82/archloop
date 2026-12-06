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
  return (
    <Card title="Reproducible Benchmark" right={<span className="text-xs text-slate-400">{source}</span>}>
      {mode === 2 ? (
        <p className="text-sm text-warn">Live timing disabled: selected target is not this host (Mode 2). No numbers are fabricated.</p>
      ) : !med ? (
        <p className="text-sm text-slate-500">{bench && !bench.ok ? `Benchmark failed: ${bench.error ?? 'unknown error'}` : 'No benchmark data yet.'}</p>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead className="text-xs text-slate-400"><tr>
              <th className="py-1 pr-3">Variant</th><th className="pr-3 text-right">Median</th>
              <th className="pr-3 text-right">Speedup</th>
              <th className="pr-3 text-right" title={`GB/s = n × bytes-per-record / median. AoS: ${REC_BYTES_AOS} B/rec; SoA: ${REC_BYTES_SOA} B/rec`}>GB/s</th>
              <th>Verifier</th>
            </tr></thead>
            <tbody>
              {ROWS.map((r) => {
                const ms = med[r.key]
                const sp = r.sp && base && ms ? base / ms : null
                return (
                  <tr key={r.key} className="border-t border-line">
                    <td className="py-2 pr-3">{r.label}</td>
                    <td className="pr-3 text-right"><Mono>{fmtMs(ms)}</Mono></td>
                    <td className="pr-3 text-right"><Mono className={sp && sp > 1 ? 'text-pass' : ''}>{r.sp ? fmtX(sp) : '1.00x'}</Mono></td>
                    <td className="pr-3 text-right"><Mono>{fmtGBs(gbps(n, r.bytes, ms))}</Mono></td>
                    <td>{r.sp ? (score ? <Badge tone={score.pass === score.total ? 'pass' : 'bad'}>{score.pass}/{score.total}</Badge> : <span className="text-slate-500">—</span>) : <span className="text-slate-500">reference</span>}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
          <p className="mt-2 text-xs text-slate-500">
            Median of Google Benchmark repetitions · <Mono>{n ? `${n.toLocaleString('en-US')} records` : '—'}</Mono> · GB/s uses {REC_BYTES_AOS} B/record (AoS) and {REC_BYTES_SOA} B/record (SoA).
          </p>
        </div>
      )}
    </Card>
  )
}
