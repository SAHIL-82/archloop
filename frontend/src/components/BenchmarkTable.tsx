import type { ReactNode } from 'react'
import type { Bench, Remark, Run } from '../api/types'
import { fmtGBs, fmtMs, fmtX, gbps, REC_BYTES_AOS, REC_BYTES_SOA, WORKLOAD_N } from '../lib/format'
import { verifierScore } from '../lib/trust'
import { Badge, Card, Mono } from './ui/ui'

/** Honest one-line summary of loop-vectorize remarks. */
export function vecSummary(rem: Remark[] | null | undefined): { text: string; ok: boolean } | null {
  if (!rem) return null
  const v = rem.find((r) => r.kind === 'vectorized')
  if (v) {
    const w = /vectorization width:\s*(\d+)/.exec(v.message)?.[1]
    const i = /interleaved count:\s*(\d+)/.exec(v.message)?.[1]
    return { text: `Vectorized${w ? ` (width ${w}${i ? `, interleave ${i}` : ''})` : ''}`, ok: true }
  }
  return rem.length ? { text: 'Missed / Scalar', ok: false } : { text: 'No remarks', ok: false }
}

/** Body of `run_candidate_oneshot` (brace-matched), or '' if not found. */
function oneShotBody(code: string): string {
  const at = code.indexOf('run_candidate_oneshot')
  if (at < 0) return ''
  const open = code.indexOf('{', at)
  if (open < 0) return ''
  let depth = 0
  for (let i = open; i < code.length; i++) {
    if (code[i] === '{') depth++
    else if (code[i] === '}' && --depth === 0) return code.slice(open, i + 1)
  }
  return code.slice(open)
}
/** True if the one-shot path materializes a copy (to_soa / SoAData / std::vector). */
export const usesCopy = (code: string) => /\bto_soa\s*\(|\bSoAData\b|std::vector/.test(oneShotBody(code))

const fmtMB1 = (bytes: number) => `${(bytes / 1e6).toFixed(1)} MB`
const nLabel = (n: number) => `${n / 1e6}M`
const th = 'py-2 pr-4 align-bottom font-normal'
const td = 'py-3 pr-4 align-top'

export function BenchmarkTable({ run, bench, baselineBench, mode, workload, source, baselineRemarks, candidateRemarks, candidateCode }: {
  run: Run | null; bench: Bench | null; baselineBench?: Bench | null; mode: 1 | 2 | undefined; workload: string; source: string
  baselineRemarks?: Remark[] | null; candidateRemarks?: Remark[] | null; candidateCode?: string
}) {
  const n = WORKLOAD_N[workload]
  const med = bench?.ok ? bench.median_ms : undefined
  const score = verifierScore(run)
  // Keys per backend: benchmark.median_ms.{BM_Baseline_AoS,BM_Candidate_OneShot,BM_Candidate_KernelOnly}.
  // Baseline ms falls back to the /api/baseline timing when the optimize payload omits it.
  const base = med?.BM_Baseline_AoS ?? (baselineBench?.ok ? baselineBench.median_ms?.BM_Baseline_AoS : undefined)
  const one = med?.BM_Candidate_OneShot
  const ker = med?.BM_Candidate_KernelOnly
  const hasCand = one !== undefined || ker !== undefined
  const verified = run?.outcome === 'verified' && !!score && score.pass === score.total

  const gB = gbps(n, REC_BYTES_AOS, base)
  const gO = gbps(n, REC_BYTES_AOS, one)
  const gK = gbps(n, REC_BYTES_SOA, ker)

  const timeDelta = (after?: number): ReactNode => {
    if (!base || !after) return <span className="text-mute">—</span>
    const pct = (1 - after / base) * 100
    return <Mono className={verified && pct > 0 ? 'text-pass' : ''}>{`${after - base <= 0 ? '−' : '+'}${Math.abs(after - base).toFixed(2)} ms · ${fmtX(base / after)} • ${Math.abs(pct).toFixed(1)}% ${pct >= 0 ? 'faster' : 'slower'}`}</Mono>
  }
  const gbDelta = (after: number | null): ReactNode =>
    gB === null || after === null ? <span className="text-mute">—</span> : <Mono>{`${after - gB >= 0 ? '+' : '−'}${Math.abs(after - gB).toFixed(1)} GB/s`}</Mono>

  const bVec = vecSummary(baselineRemarks)
  const cVec = vecSummary(candidateRemarks)
  const copy = candidateCode ? usesCopy(candidateCode) : null
  const memAfter = n === undefined || copy === null ? null : copy ? `+${fmtMB1(n * 8)} for ${nLabel(n)}` : '0 MB — in-place'
  const memKernel = n === undefined || copy === null ? null : `+${fmtMB1(n * 8)} resident SoA (pre-converted)`

  return (
    <Card title="Reproducible Benchmark · Before vs After" right={<span className="font-mono text-xs text-body">{source}</span>}>
      {mode === 2 ? (
        <p className="text-sm text-warn">Live timing disabled: selected target is not this host (Mode 2). No numbers are fabricated.</p>
      ) : !med && base === undefined ? (
        <p className="text-sm text-mute">{bench && !bench.ok ? `Benchmark failed: ${bench.error ?? 'unknown error'}` : 'No benchmark data yet.'}</p>
      ) : (
        <div className="space-y-5">
          <div className="grid grid-cols-[1fr_auto_1fr_auto_1fr] items-center gap-3 rounded-lg border border-line bg-raised px-5 py-4" role="group" aria-label="Before and after summary">
            <div><div className="eyebrow">Before · Baseline AoS</div><Mono className="text-2xl font-semibold">{fmtMs(base)}</Mono></div>
            <span aria-hidden="true" className="text-xl text-mute">→</span>
            <div><div className="eyebrow">After · One-Shot</div><Mono className="text-2xl font-semibold">{hasCand ? fmtMs(one) : '—'}</Mono></div>
            <span aria-hidden="true" className="text-xl text-mute">→</span>
            <div><div className="eyebrow">Speedup</div><Mono className={`text-2xl font-semibold ${verified ? 'text-pass' : ''}`}>{base && one ? fmtX(base / one) : '—'}</Mono></div>
          </div>
          {!hasCand && <p className="text-sm text-mute">Candidate not yet benchmarked — showing the baseline reference only.</p>}
          <div className="scroll-contain overflow-x-auto">
            <table className="w-full min-w-[56rem] text-left text-sm">
              <caption className="sr-only">Before versus after comparison across five factors</caption>
              <thead className="eyebrow"><tr>
                <th scope="col" className={th}>Factor</th><th scope="col" className={th}>Before (Baseline AoS)</th>
                <th scope="col" className={th}>After (One-Shot)</th><th scope="col" className={th}>After (Kernel-Only)</th>
                <th scope="col" className={th}>Delta / Improvement</th>
              </tr></thead>
              <tbody>
                <tr className="border-t border-line">
                  <th scope="row" className={`${td} font-medium`}>Median Execution Time</th>
                  <td className={td}><Mono>{fmtMs(base)}</Mono></td>
                  <td className={td}><Mono>{fmtMs(one)}</Mono></td>
                  <td className={td}><Mono>{fmtMs(ker)}</Mono></td>
                  <td className={`${td} space-y-0.5`}><div><span className="text-mute">One-shot </span>{timeDelta(one)}</div><div><span className="text-mute">Kernel </span>{timeDelta(ker)}</div></td>
                </tr>
                <tr className="border-t border-line">
                  <th scope="row" className={`${td} font-medium`} title={`GB/s = n × bytes-per-record / median. AoS ${REC_BYTES_AOS} B/rec; SoA ${REC_BYTES_SOA} B/rec`}>Effective Throughput</th>
                  <td className={td}><Mono>{fmtGBs(gB)}</Mono></td>
                  <td className={td}><Mono>{fmtGBs(gO)}</Mono></td>
                  <td className={td}><Mono>{fmtGBs(gK)}</Mono></td>
                  <td className={`${td} space-y-0.5`}><div><span className="text-mute">One-shot </span>{gbDelta(gO)}</div><div><span className="text-mute">Kernel </span>{gbDelta(gK)}</div></td>
                </tr>
                <tr className="border-t border-line">
                  <th scope="row" className={`${td} font-medium`}>Compiler Vectorization</th>
                  <td className={td}>{bVec ? <Badge tone={bVec.ok ? 'neutral' : 'warn'}>{bVec.text}</Badge> : <span className="text-mute">—</span>}</td>
                  <td className={td} colSpan={2}>{cVec ? <Badge tone="neutral">{cVec.text}</Badge> : <span className="text-mute">—</span>}</td>
                  <td className={td}>{bVec && cVec ? <Mono>{bVec.text.split(' ')[0]} → {cVec.text.split(' ')[0]}</Mono> : <span className="text-mute">—</span>}</td>
                </tr>
                <tr className="border-t border-line">
                  <th scope="row" className={`${td} font-medium`}>Extra Memory Footprint</th>
                  <td className={td}><Mono>0 MB — in-place AoS</Mono></td>
                  <td className={td}>{memAfter ? <Mono>{memAfter}</Mono> : <span className="text-mute">—</span>}</td>
                  <td className={td}>{memKernel ? <Mono>{memKernel}</Mono> : <span className="text-mute">—</span>}</td>
                  <td className={td}>{n !== undefined && copy !== null ? <div className="space-y-0.5"><div><span className="text-mute">One-shot </span><Mono>{copy ? `+${fmtMB1(n * 8)}` : '0 MB'}</Mono></div><div><span className="text-mute">Kernel </span><Mono>{`+${fmtMB1(n * 8)}`}</Mono></div></div> : <span className="text-mute">—</span>}</td>
                </tr>
                <tr className="border-t border-line">
                  <th scope="row" className={`${td} font-medium`}>Adversarial Verification</th>
                  <td className={td}><span className="text-body">Reference</span></td>
                  <td className={td} colSpan={2}>{score ? <Badge tone={score.pass === score.total ? 'pass' : 'bad'}>{score.pass}/{score.total} {score.pass === score.total ? 'PASS' : `PASS · ${score.total - score.pass} failing`}</Badge> : <span className="text-mute">—</span>}</td>
                  <td className={td}>{score ? <Mono>{score.pass === score.total ? 'bit-for-bit match' : `${score.total - score.pass} case(s) failing`}</Mono> : <span className="text-mute">—</span>}</td>
                </tr>
              </tbody>
            </table>
          </div>
          <p className="text-xs text-mute">
            Median of Google Benchmark repetitions · <Mono>{n ? `${n.toLocaleString('en-US')} records` : '—'}</Mono> · SoA copy = n × 8 B (int32 reading + int32 valid).
          </p>
        </div>
      )}
    </Card>
  )
}
