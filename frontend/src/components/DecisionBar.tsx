import { useState } from 'react'
import { Card } from './ui/ui'

export function DecisionBar({ approveDisabledReason, canApprove, canRevise, canReject, busy, onApprove, onRevise, onReject }: {
  approveDisabledReason?: string; canApprove: boolean; canRevise: boolean; canReject: boolean; busy: boolean
  onApprove: (threshold: number) => void; onRevise: () => void; onReject: (reason: string) => void
}) {
  const [threshold, setThreshold] = useState('0')
  const [reason, setReason] = useState('')
  const t = Number(threshold)
  const tOk = threshold.trim() !== '' && Number.isInteger(t) && t >= -(2 ** 31) && t < 2 ** 31
  const btn = 'rounded px-4 py-2 text-sm font-semibold disabled:cursor-not-allowed disabled:opacity-40'
  return (
    <Card title="Human Decision">
      <div className="flex flex-wrap items-end gap-4">
        <div>
          <label htmlFor="thr" className="mb-1 block text-xs uppercase tracking-wider text-slate-400">Threshold (int32)</label>
          <input id="thr" inputMode="numeric" value={threshold} onChange={(e) => setThreshold(e.target.value)}
            className={`w-32 rounded border bg-bg px-3 py-2 font-mono text-sm tabular-nums outline-none ${tOk ? 'border-line focus:border-accent' : 'border-accent'}`} />
        </div>
        <button className={`${btn} bg-pass text-black`} disabled={!canApprove || busy || !tOk || !!approveDisabledReason} onClick={() => onApprove(t)}
          title={approveDisabledReason ?? (canApprove ? '' : 'Enabled only for a verified candidate')}>
          Approve &amp; Run Full Dataset
        </button>
        <button className={`${btn} border border-warn text-warn`} disabled={!canRevise || busy} onClick={onRevise}
          title={canRevise ? '' : 'Enter a constraint in the configuration bar first'}>
          Revise with Constraint
        </button>
        <div className="flex items-end gap-2">
          <input aria-label="Reject reason" placeholder="Reject reason (optional)" maxLength={500} value={reason}
            onChange={(e) => setReason(e.target.value)} className="w-56 rounded border border-line bg-bg px-3 py-2 text-sm outline-none focus:border-accent" />
          <button className={`${btn} border border-accent text-accent`} disabled={!canReject || busy} onClick={() => onReject(reason)}>
            Reject &amp; Keep Baseline
          </button>
        </div>
      </div>
      {!tOk && <p className="mt-2 text-xs text-accent">Threshold must be an integer in the int32 range.</p>}
    </Card>
  )
}
