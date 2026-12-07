import { useState } from 'react'
import { Card } from './ui/ui'

export function DecisionBar({ approveDisabledReason, canApprove, canRevise, canReject, busy, rejectLabel = 'Reject & Keep Baseline', onApprove, onRevise, onReject }: {
  approveDisabledReason?: string; canApprove: boolean; canRevise: boolean; canReject: boolean; busy: boolean; rejectLabel?: string
  onApprove: (threshold: number) => void; onRevise: () => void; onReject: (reason: string) => void
}) {
  const [threshold, setThreshold] = useState('0')
  const [reason, setReason] = useState('')
  const t = Number(threshold)
  const tOk = threshold.trim() !== '' && Number.isInteger(t) && t >= -(2 ** 31) && t < 2 ** 31
  return (
    <Card title="Human Decision">
      <div className="flex flex-wrap items-end gap-x-4 gap-y-3">
        <div>
          <label htmlFor="thr" className="eyebrow mb-1.5 block">Threshold (int32)</label>
          <input id="thr" name="threshold" autoComplete="off" inputMode="numeric" spellCheck={false} value={threshold} onChange={(e) => setThreshold(e.target.value)}
            aria-invalid={!tOk} aria-describedby={tOk ? undefined : 'thr-err'}
            className={`field w-32 font-mono tabular-nums ${tOk ? '' : '!border-accent'}`} />
        </div>
        <button type="button" className="btn btn-primary" disabled={!canApprove || busy || !tOk || !!approveDisabledReason} onClick={() => onApprove(t)}
          title={approveDisabledReason ?? (canApprove ? '' : 'Enabled only for a verified candidate')}>
          Approve &amp; Run Full Dataset
        </button>
        <button type="button" className="btn btn-secondary" disabled={!canRevise || busy} onClick={onRevise}
          title={canRevise ? '' : 'Enter a constraint in the configuration bar first'}>
          Revise with Constraint
        </button>
        <div className="flex items-end gap-2">
          <input aria-label="Reject reason" name="reject_reason" autoComplete="off" placeholder="Reject reason (optional)…" maxLength={500} value={reason}
            onChange={(e) => setReason(e.target.value)} className="field w-56" />
          <button type="button" className="btn btn-danger" disabled={!canReject || busy} onClick={() => onReject(reason)}>
            {rejectLabel}
          </button>
        </div>
      </div>
      {!tOk && <p id="thr-err" role="alert" className="mt-2 text-xs text-accent-hi">Threshold must be an integer in the int32 range.</p>}
    </Card>
  )
}
