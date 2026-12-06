import type { AsmMetrics } from '../api/types'
import { Card } from './ui/ui'

type Row = { label: string; before: string; after: string; better?: 'lower' | 'higher' }
const num = (n: number | undefined | null, d = 0) => (n == null ? '—' : n.toFixed(d))

function rows(b: AsmMetrics | null, a: AsmMetrics | null): Row[] {
  const hb = b?.hot_loop, ha = a?.hot_loop
  const r: Row[] = [
    { label: 'Elements / iteration', before: num(b?.elements_per_iteration), after: a ? num(a.elements_per_iteration) : '—', better: 'higher' },
    { label: 'Conditional branches (hot loop / function)', before: hb ? `${hb.conditional_branches} / ${b!.function.conditional_branches}` : '—',
      after: ha ? `${ha.conditional_branches} / ${a!.function.conditional_branches}` : '—', better: 'lower' },
    { label: 'SIMD vector ops (hot loop / function)', before: hb ? `${hb.simd_ops} / ${b!.function.simd_ops}` : '—',
      after: ha ? `${ha.simd_ops} / ${a!.function.simd_ops}` : '—', better: 'higher' },
  ]
  if (b?.mca || a?.mca) {
    r.push({ label: 'llvm-mca Block RThroughput (cycles)', before: num(b?.mca?.block_rthroughput, 1), after: num(a?.mca?.block_rthroughput, 1), better: 'lower' })
    r.push({ label: 'llvm-mca IPC', before: num(b?.mca?.ipc, 2), after: num(a?.mca?.ipc, 2), better: 'higher' })
  }
  return r
}

export function AsmEvidence({ before, after, note }: { before: AsmMetrics | null; after: AsmMetrics | null; note: string }) {
  if (!before && !after) return null
  return (
    <Card title="Static Assembly Evidence (Estimated — Not Runtime Measured)">
      <table className="w-full text-sm">
        <thead>
          <tr className="text-left text-xs uppercase tracking-wider text-slate-400">
            <th className="pb-1 font-medium">Metric</th><th className="pb-1 text-right font-medium">Before</th><th className="pb-1 text-right font-medium">After</th>
          </tr>
        </thead>
        <tbody className="font-mono tabular-nums">
          {rows(before, after).map((r) => (
            <tr key={r.label} className="border-t border-line">
              <td className="py-1.5 font-sans text-slate-300">{r.label}</td>
              <td className="py-1.5 text-right text-slate-200">{r.before}</td>
              <td className="py-1.5 text-right text-slate-200">{r.after}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {!before?.mca && !after?.mca && <p className="mt-2 text-xs text-slate-500">llvm-mca not available for this target/host — simulated cycles omitted.</p>}
      <p className="mt-2 text-xs text-warn">{note}</p>
    </Card>
  )
}
