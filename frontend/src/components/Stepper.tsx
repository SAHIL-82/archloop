import type { CustomCppResp, Run } from '../api/types'
import { verifierScore } from '../lib/trust'
import { Card, Mono } from './ui/ui'

export type StepState = 'pending' | 'active' | 'done' | 'failed' | 'skipped'
export type Phase = 'idle' | 'baseline' | 'optimizing' | 'review' | 'executing' | 'done' | 'rejected'

export const STEP_NAMES = ['Baseline & Clang', 'Agnes 3.0 Flash', 'Adversarial Verifier', 'Google Benchmark', 'Human Review Gate']

export function computeSteps(phase: Phase, run: Run | null, baselineOk: boolean | null): { state: StepState; note?: string }[] {
  const S = (state: StepState, note?: string) => ({ state, note })
  if (phase === 'idle') return STEP_NAMES.map(() => S('pending'))
  if (phase === 'baseline') return [S('active'), S('pending'), S('pending'), S('pending'), S('pending')]
  if (phase === 'optimizing') {
    const w = 'running in orchestrator'
    return [S('done'), S('active', w), S('active', w), S('active', w), S('pending')]
  }
  if (!run) return [S(baselineOk === false ? 'failed' : 'done'), S('pending'), S('pending'), S('pending'), S('pending')]
  const o = run.outcome
  if (o === 'baseline_compile_failed') return [S('failed', 'baseline did not compile'), S('skipped'), S('skipped'), S('skipped'), S('skipped')]
  if (o.startsWith('negative_control')) return [S('done', 'not vectorizable'), S('skipped', 'no AI call'), S('skipped'), S('skipped'), S('done', 'baseline retained')]
  const atts = run.attempts
  const anyAgnes = atts.some((a) => a.agnes)
  const last = atts[atts.length - 1]
  const agnesFail = o === 'agnes_unavailable_baseline_retained'
  const verifierRan = atts.some((a) => a.verifier)
  const verifierFail = atts.some((a) => a.status === 'verifier_failed')
  const benchRan = atts.some((a) => a.benchmark)
  const speedFail = atts.some((a) => a.status === 'verified_but_slower')
  const verified = o === 'verified'
  const human: { state: StepState; note?: string } =
    phase === 'done' || phase === 'rejected' || phase === 'executing' ? S('done') : verified ? S('active', 'awaiting decision') : S('skipped', 'baseline retained')
  return [
    S('done'),
    agnesFail ? S('failed', last?.error) : anyAgnes ? S('done', `${atts.length} attempt${atts.length > 1 ? 's' : ''}`) : S('skipped'),
    !verifierRan && !verified ? S(agnesFail ? 'skipped' : 'failed', 'no verifier result') : verified ? S('done', (() => { const v = verifierScore(run); return v ? `${v.pass}/${v.total} cases` : undefined })()) : verifierFail && !benchRan ? S('failed') : S('done'),
    run.mode === 2 ? S('skipped', 'timing disabled (cross-target)') : verified ? S('done') : speedFail ? S('failed', 'not faster than baseline') : S('skipped'),
    human,
  ]
}

/** Stepper for custom_cpp_static: no verifier / benchmark runs, so those steps are always skipped. */
export function computeCustomSteps(phase: Phase, custom: CustomCppResp | null): { state: StepState; note?: string }[] {
  const S = (state: StepState, note?: string) => ({ state, note })
  const skipV = S('skipped', 'static mode — no execution')
  const skipB = S('skipped', 'static mode — asm/mca only')
  if (phase === 'idle') return STEP_NAMES.map(() => S('pending'))
  if (phase === 'baseline' || phase === 'optimizing') return [S('done'), S('active', 'running in orchestrator'), skipV, skipB, S('pending')]
  if (!custom) return [S('failed', 'request failed'), S('skipped'), skipV, skipB, S('skipped')]
  const n = custom.attempts.length
  const review = S('done', 'static review only')
  if (custom.outcome === 'snippet_compile_failed') return [S('failed', 'snippet did not compile'), S('skipped'), skipV, skipB, S('skipped', 'nothing to review')]
  const attempts = `${n} attempt${n === 1 ? '' : 's'}`
  const ok = custom.outcome === 'static_vectorized_unverified'
  const agnes = ok || custom.outcome === 'not_vectorizable_original_retained' ? S('done', attempts) : S('failed', `${custom.outcome.replace(/_/g, ' ')} (${attempts})`)
  return [S('done'), agnes, skipV, skipB, review]
}

const STYLE: Record<StepState, string> = {
  pending: 'border-line text-mute',
  active: 'border-warn/70 bg-warn/10 text-warn',
  done: 'border-line-strong bg-white/[0.03] text-ink',
  failed: 'border-accent/70 bg-accent/10 text-accent-hi',
  skipped: 'border-line border-dashed text-mute',
}
const GLYPH: Record<StepState, string> = { pending: '○', active: '◐', done: '✓', failed: '✕', skipped: '–' }

export function Stepper({ steps, elapsed }: { steps: { state: StepState; note?: string }[]; elapsed: number | null }) {
  return (
    <Card>
      <ol className="grid gap-3 sm:grid-cols-2 lg:grid-cols-5" aria-label="Pipeline progress">
        {steps.map((s, i) => (
          <li key={i} className={`min-w-0 rounded-md border px-3 py-2.5 ${STYLE[s.state]}`} aria-current={s.state === 'active' ? 'step' : undefined}>
            <div className="flex items-start gap-2 text-sm font-medium tracking-[-0.01em]">
              <span aria-hidden="true" className={`mt-px ${s.state === 'active' ? 'animate-pulse' : ''}`}>{GLYPH[s.state]}</span>
              <span className="min-w-0 text-ink">{i + 1}. {STEP_NAMES[i]}</span>
            </div>
            <div className="mt-1 min-h-4 pl-6 text-xs leading-4 [overflow-wrap:anywhere] line-clamp-2" title={s.note}>
              <span className="sr-only">Status: </span>{s.note ?? s.state}
              {s.state === 'active' && elapsed != null && i === 1 && <Mono> · {elapsed} s</Mono>}
            </div>
          </li>
        ))}
      </ol>
    </Card>
  )
}
