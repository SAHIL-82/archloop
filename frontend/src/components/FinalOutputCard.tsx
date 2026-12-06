import type { ExecuteResp, Run } from '../api/types'
import { downloadJson, fmtInt, fmtMs, fmtTime } from '../lib/format'
import { Badge, Card, Mono } from './ui/ui'

const Row = ({ k, v }: { k: string; v: string }) => (
  <div className="flex justify-between gap-4 border-t border-line py-2 text-sm"><span className="text-body">{k}</span><Mono>{v}</Mono></div>
)

export function FinalOutputCard({ exec, run }: { exec: ExecuteResp; run: Run | null }) {
  const a = exec.aggregate_result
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
        <p className="mt-3 text-sm text-accent-hi">Executor error: {exec.baseline.error || exec.candidate.error}</p>
      )}
      <button type="button" className="btn btn-secondary mt-4"
        onClick={() => downloadJson(`archloop_report_${exec.workload}.json`, { run, execute: exec })}>
        Download JSON Report
      </button>
    </Card>
  )
}
