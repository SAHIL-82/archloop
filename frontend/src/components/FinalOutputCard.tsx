import type { ExecuteResp, Run } from '../api/types'
import { downloadJson, fmtInt, fmtMs, fmtTime } from '../lib/format'
import { Badge, Card, Mono } from './ui/ui'

export function FinalOutputCard({ exec, run }: { exec: ExecuteResp; run: Run | null }) {
  const a = exec.aggregate_result
  const Row = ({ k, v }: { k: string; v: string }) => (
    <div className="flex justify-between border-t border-line py-1.5 text-sm"><span className="text-slate-400">{k}</span><Mono>{v}</Mono></div>
  )
  return (
    <Card title="Final Processed Output"
      right={<Badge tone={exec.results_match ? 'pass' : 'bad'}>{exec.results_match ? 'Candidate matches baseline' : 'MISMATCH vs baseline'}</Badge>}>
      <div className="grid gap-6 md:grid-cols-2">
        <div>
          <Row k="Workload" v={exec.workload} />
          <Row k="Threshold" v={fmtInt(exec.threshold)} />
          <Row k="valid_count" v={fmtInt(a.valid_count)} />
          <Row k="sum_readings" v={fmtInt(a.sum_readings)} />
          <Row k="max_reading" v={fmtInt(a.max_reading)} />
        </div>
        <div>
          <Row k="Baseline wall time" v={fmtMs(exec.baseline.wall_ms)} />
          <Row k="Candidate wall time" v={fmtMs(exec.candidate.wall_ms)} />
          <Row k="Host" v={`${exec.host.os} ${exec.host.arch}`} />
          <Row k="Executed" v={fmtTime(exec.ts)} />
        </div>
      </div>
      {(!exec.baseline.ok || !exec.candidate.ok) && (
        <p className="mt-3 text-sm text-accent">Executor error: {exec.baseline.error || exec.candidate.error}</p>
      )}
      <button className="mt-4 rounded border border-line px-4 py-2 text-sm hover:border-accent"
        onClick={() => downloadJson(`archloop_report_${exec.workload}.json`, { run, execute: exec })}>
        Download JSON Report
      </button>
    </Card>
  )
}
