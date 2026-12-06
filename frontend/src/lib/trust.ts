import type { Run } from '../api/types'

export type TrustKind = 'none' | 'unverified' | 'validated' | 'static' | 'rejected'
export interface Trust { kind: TrustKind; label: string; detail: string }

export function verifierScore(run: Run | null): { pass: number; total: number } | null {
  if (!run) return null
  const v = [...run.attempts].reverse().find((a) => a.verifier)?.verifier
  if (!v) return null
  const vals = Object.values(v.cases)
  return { pass: vals.filter((x) => x === 'pass').length, total: vals.length }
}

export function deriveTrust(run: Run | null, rejected: boolean, busy: boolean): Trust {
  if (!run) {
    return busy
      ? { kind: 'unverified', label: 'Unverified Agnes Proposal', detail: 'Awaiting orchestrator result.' }
      : { kind: 'none', label: 'No run yet', detail: 'Run Analyze & Optimize to produce evidence.' }
  }
  if (rejected) return { kind: 'rejected', label: 'Rejected / Baseline Retained', detail: 'Human rejected; candidate reset to stub.' }
  if (run.outcome === 'verified') {
    const s = verifierScore(run)
    if (run.mode === 1) {
      return s && s.pass === s.total && s.total > 0
        ? { kind: 'validated', label: `Independently Validated ${s.pass}/${s.total}`, detail: 'Verifier and Google Benchmark ran natively on this host.' }
        : { kind: 'unverified', label: 'Unverified Agnes Proposal', detail: 'Verifier report incomplete.' }
    }
    return { kind: 'static', label: 'Cross-Target Static', detail: 'Compiled with target flags; verified on host only. No timing for the target.' }
  }
  return { kind: 'rejected', label: 'Rejected / Baseline Retained', detail: `Outcome: ${run.outcome}` }
}

export const canApprove = (t: Trust) => t.kind === 'validated' || t.kind === 'static'
