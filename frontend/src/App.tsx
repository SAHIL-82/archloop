import { MotionConfig } from 'motion/react'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { api, toApiError } from './api/client'
import type { BaselineResp, CustomCppResp, Bench, ExecuteResp, FailuresResp, Run, SystemInfo } from './api/types'
import { AgnesPanel } from './components/AgnesPanel'
import { AsmEvidence } from './components/AsmEvidence'
import { AttemptTrace } from './components/AttemptTrace'
import { BenchmarkTable } from './components/BenchmarkTable'
import { CodeDiff } from './components/CodeDiff'
import { type Config, ConfigBar } from './components/ConfigBar'
import { DecisionBar } from './components/DecisionBar'
import { FailureLog } from './components/FailureLog'
import { FinalOutputCard } from './components/FinalOutputCard'
import { Header } from './components/Header'
import { RemarksPanel } from './components/RemarksPanel'
import { SimulatorLauncher } from './components/simulator/SimulatorLauncher'
import { computeCustomSteps, computeSteps, type Phase, Stepper } from './components/Stepper'
import { TrustBadge } from './components/TrustBadge'
import { type BannerInfo, Badge, bannerFromError, Card, ErrorBanner } from './components/ui/ui'
import { Showcase } from './components/showcase/Showcase'
import { scrollToId } from './lib/scroll'
import { useTheme } from './lib/theme'
import { canApprove, deriveTrust } from './lib/trust'

const OUTCOME_NOTE: Record<string, string> = {
  failed_all_attempts_restored: 'All attempts failed; candidate_kernel.hpp was restored to its previous contents.',
  agnes_unavailable_baseline_retained: 'Agnes was unavailable; baseline retained.',
  not_vectorizable_baseline_retained: 'Agnes judged the loop not vectorizable; baseline retained.',
  negative_control_retained_baseline: 'Loop-carried dependency is not vectorizable; baseline retained, no AI call made.',
  negative_control_unexpected_vectorized: 'Negative control unexpectedly vectorized — investigate.',
  baseline_compile_failed: 'Baseline failed to compile with the selected flags.',
  internal_error_restored: 'Internal orchestrator error; candidate restored.',
}

export default function App() {
  const { theme, toggle: toggleTheme } = useTheme()
  const [sys, setSys] = useState<SystemInfo | null>(null)
  const [cfg, setCfg] = useState<Config>({ target_id: 'apple_silicon', purpose: 'max_throughput', workload: 'telemetry_1m', constraint: '', customCode: '', simulate429: false })
  const [phase, setPhase] = useState<Phase>('idle')
  const [baseline, setBaseline] = useState<BaselineResp | null>(null)
  const [run, setRun] = useState<Run | null>(null)
  const [custom, setCustom] = useState<CustomCppResp | null>(null)
  const [exec, setExec] = useState<ExecuteResp | null>(null)
  const [rejected, setRejected] = useState(false)
  const [failures, setFailures] = useState<FailuresResp | null>(null)
  const [logOpen, setLogOpen] = useState(false)
  const [banners, setBanners] = useState<(BannerInfo & { id: number; tone?: 'warn' })[]>([])
  const [elapsed, setElapsed] = useState<number | null>(null)
  // The selection that produced the results on screen; the dropdowns may have moved on since.
  const [ran, setRan] = useState<{ target_id: string; purpose: string; workload: string } | null>(null)
  const [resetting, setResetting] = useState(false)
  const bid = useRef(0)

  const pushBanner = useCallback((b: BannerInfo, tone?: 'warn') => setBanners((x) => [...x, { ...b, id: ++bid.current, tone }]), [])
  const clearBanners = () => setBanners([])

  const loadFailures = useCallback(async () => {
    try { setFailures(await api.failures()) } catch { /* surfaced by the system banner; keep last value */ }
  }, [])

  const loadSystem = useCallback(async () => {
    try {
      const s = await api.system()
      setSys(s)
      setCfg((c) => {
        if (!c.customCode) c = { ...c, customCode: s.custom_cpp_sample }
        const t = s.targets[c.target_id] ? c.target_id : Object.keys(s.targets)[0]
        const p = s.purposes[c.purpose] ? c.purpose : Object.keys(s.purposes)[0]
        return { ...c, target_id: t, purpose: p }
      })
      return true
    } catch (e) {
      pushBanner(bannerFromError('Backend unavailable — cannot load /api/system', toApiError(e, 'GET /api/system')))
      return false
    }
  }, [pushBanner])

  useEffect(() => {
    // eslint-disable-next-line react-hooks/set-state-in-effect
    void loadSystem(); void loadFailures()
    const t = setInterval(loadFailures, 10_000)
    return () => clearInterval(t)
  }, [loadSystem, loadFailures])

  useEffect(() => {
    if (phase !== 'optimizing') return
    const t0 = Date.now()
    const t = setInterval(() => setElapsed(Math.floor((Date.now() - t0) / 1000)), 1000)
    return () => { clearInterval(t); setElapsed(null) }
  }, [phase])

  const busy = resetting || phase === 'baseline' || phase === 'optimizing' || phase === 'executing'

  async function analyze(constraint: string) {
    clearBanners()
    setRun(null); setExec(null); setBaseline(null); setRejected(false); setCustom(null)
    setRan({ target_id: cfg.target_id, purpose: cfg.purpose, workload: cfg.workload })
    if (cfg.workload === 'custom_cpp_static') {
      setPhase('optimizing')
      try {
        const r = await api.customCpp({ target_id: cfg.target_id, purpose: cfg.purpose, code: cfg.customCode, user_constraint: constraint.trim() || undefined })
        setCustom(r)
        if (r.outcome !== 'static_vectorized_unverified') {
          pushBanner({ title: `Run ended: ${r.outcome}`, message: 'No acceptable vectorized rewrite; original snippet retained.', raw: r.error }, 'warn')
        }
      } catch (e) {
        pushBanner(bannerFromError('Custom C++ analysis failed', toApiError(e, 'POST /api/custom_cpp')))
      }
      setPhase('done'); void loadFailures(); return
    }
    const sel = { target_id: cfg.target_id, purpose: cfg.purpose, workload: cfg.workload }
    setPhase('baseline')
    try {
      const b = await api.baseline(sel)
      setBaseline(b)
      if (!b.remarks.ok) pushBanner({ title: 'Baseline compile failed', message: 'Clang could not compile the baseline with the selected target flags.', raw: b.remarks.compile_errors })
      if (b.build && !b.build.ok) pushBanner({ title: 'Native build failed', message: 'Engine build failed; timings unavailable.', raw: b.build.errors })
      if (b.timing && !b.timing.ok) pushBanner({ title: 'Baseline benchmark failed', message: b.timing.error ?? 'unknown error' }, 'warn')
    } catch (e) {
      pushBanner(bannerFromError('Baseline step failed', toApiError(e, 'POST /api/baseline')))
      setRan(null); setPhase('idle'); void loadFailures(); return
    }
    setPhase('optimizing')
    try {
      const r = await api.optimize({ ...sel, user_constraint: constraint.trim() || undefined, simulate_429: cfg.simulate429 })
      setRun(r)
      await loadSystem() // the installed candidate may have changed
      if (r.outcome !== 'verified') {
        pushBanner({
          title: `Run ended: ${r.outcome}`, message: OUTCOME_NOTE[r.outcome] ?? r.note ?? 'Baseline retained.',
          raw: r.error,
        }, r.outcome.startsWith('negative_control_retained') ? 'warn' : undefined)
      }
      setPhase(r.outcome === 'verified' ? 'review' : 'done')
    } catch (e) {
      pushBanner(bannerFromError('Optimize step failed', toApiError(e, 'POST /api/optimize')))
      setRan(null); setPhase('idle')
    }
    void loadFailures()
  }

  async function approve(threshold: number) {
    if (!run) return
    setPhase('executing')
    try {
      const r = await api.execute(run.workload, threshold)
      setExec(r)
      await loadSystem()
      if (!r.results_match) pushBanner({ title: 'Result mismatch', message: 'Candidate output differs from baseline on the full dataset.' })
      setPhase('done')
    } catch (e) {
      pushBanner(bannerFromError('Execute failed', toApiError(e, 'POST /api/execute')))
      setPhase('review')
    }
    void loadFailures()
  }

  async function reject(reason: string) {
    setResetting(true)
    try {
      const r = await api.reject(run?.run_id ?? null, reason.trim() || null)
      setRejected(true); setPhase('rejected')
      if (!r.rebuild_ok) pushBanner({ title: 'Candidate reset, but rebuild failed', message: 'candidate_kernel.hpp was restored to the stub; engine rebuild reported an error.' }, 'warn')
      await loadSystem()
    } catch (e) {
      pushBanner(bannerFromError('Reject failed', toApiError(e, 'POST /api/reject')))
    } finally {
      setResetting(false)
    }
    void loadFailures()
  }

  const trust = deriveTrust(run, rejected, phase === 'optimizing')
  const shownWorkload = ran?.workload ?? cfg.workload
  const changed = !!ran && phase !== 'idle' && (ran.workload !== cfg.workload || ran.target_id !== cfg.target_id || ran.purpose !== cfg.purpose)
  const steps = shownWorkload === 'custom_cpp_static' ? computeCustomSteps(phase, custom) : computeSteps(phase, run, baseline ? baseline.remarks.ok : null)
  const lastAgnes = useMemo(() => [...(run?.attempts ?? [])].reverse().find((a) => a.agnes)?.agnes ?? null, [run])
  const lastCandRemarks = useMemo(() => [...(run?.attempts ?? [])].reverse().find((a) => a.candidate_remarks)?.candidate_remarks ?? null, [run])
  const mode = run?.mode ?? baseline?.mode ?? sys?.target_modes[ran?.target_id ?? cfg.target_id]

  let bench: Bench | null = null
  let benchSource = ''
  const attBench = [...(run?.attempts ?? [])].reverse().find((a) => a.benchmark)?.benchmark
  if (run && (run.benchmark || attBench)) {
    bench = (run.benchmark ?? attBench) as Bench
    benchSource = run.outcome === 'verified' ? 'candidate under test' : 'last benchmarked attempt (not accepted)'
  } else if (baseline?.timing) {
    bench = baseline.timing
    benchSource = 'pre-optimization: currently installed candidate'
  }

  const isCustom = shownWorkload === 'custom_cpp_static'
  const isNeg = shownWorkload === 'negative_control'
  const proposal = rejected ? undefined : run?.candidate_code
  const candidateText = proposal ?? sys?.candidate_source ?? ''
  const hasRun = phase !== 'idle'

  return (
    <MotionConfig reducedMotion="user">
    <div className="min-h-screen">
      <a href="#main" className="sr-only focus:not-sr-only focus:fixed focus:left-3 focus:top-3 focus:z-50 focus:rounded-md focus:bg-accent focus:px-3 focus:py-2 focus:text-white">Skip to main content</a>
      <Header sys={sys} failureTotal={failures?.total ?? null} onOpenLog={() => { setLogOpen(true); void loadFailures() }} theme={theme} onToggleTheme={toggleTheme} />
      <main id="main">
      <Showcase sys={sys} targetId={cfg.target_id} workload={cfg.workload} busy={busy}
        onTarget={(id) => setCfg((c) => ({ ...c, target_id: id }))}
        onWorkload={(w) => setCfg((c) => ({ ...c, workload: w }))}
        onCta={() => scrollToId('config', 'analyze-btn')} />
      <section id="workbench" aria-labelledby="workbench-title" className="mx-auto max-w-[1400px] scroll-mt-20 space-y-5 px-6 pb-16 pt-14">
        <div className="flex flex-wrap items-end justify-between gap-3">
          <div>
            <p className="eyebrow">Workbench</p>
            <h2 id="workbench-title" className="text-3xl font-bold tracking-[-0.035em]">Precision optimization</h2>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            {isCustom && <Badge tone="warn">Static C++ Mode — Assembly &amp; llvm-mca Only (No Execution)</Badge>}
            {!isCustom && mode === 1 && <Badge tone="neutral">Mode 1: Native Run + Live Benchmarks</Badge>}
            {!isCustom && mode === 2 && <Badge tone="warn">Mode 2: Cross-Target Static Remarks — Live Timing Disabled</Badge>}
          </div>
        </div>
        <div aria-live="polite" className="space-y-3 empty:hidden">
        {banners.map((b) => (
          <ErrorBanner key={b.id} info={b} tone={b.tone} onDismiss={() => setBanners((x) => x.filter((y) => y.id !== b.id))} />
        ))}
        </div>
        {!sys && banners.length > 0 && (
          <button type="button" className="btn btn-secondary" onClick={() => { clearBanners(); void loadSystem(); void loadFailures() }}>Retry Connection</button>
        )}
        <div id="config" className="scroll-mt-24"><ConfigBar sys={sys} cfg={cfg} setCfg={setCfg} busy={busy} onRun={() => void analyze(cfg.constraint)} /></div>
        {changed && (
          <p role="status" className="text-sm text-warn">
            Config changed — click Analyze to run for {cfg.workload} on {sys?.targets[cfg.target_id]?.label ?? cfg.target_id}. Results below are from {ran.workload}.
          </p>
        )}
        <Stepper steps={steps} elapsed={elapsed} />
        {hasRun && isCustom && custom && (
          <>
            <div className="rounded-lg border border-warn/50 bg-warn/10 px-4 py-3 text-sm font-medium text-warn"><span aria-hidden="true">⚠ </span>{custom.badge}</div>
            {custom.semantic_drift_warning.length > 0 && (
              <div role="alert" className="rounded-lg border border-warn bg-warn/15 px-4 py-3 text-sm text-warn">
                <strong>semantic_drift_warning:</strong> Agnes’s rewrite may not preserve behavior. Do not trust the code below without review.
                <ul className="mt-1 list-disc pl-5 text-xs">{custom.semantic_drift_warning.map((w, i) => <li key={i}>{w}</li>)}</ul>
              </div>
            )}
            <CodeDiff title="Before vs After (C++ snippet)" baseline={custom.before_code} candidate={custom.after_code ?? custom.before_code}
              baselineLabel="your snippet (original)" candidateLabel={custom.after_code ? `Agnes rewrite${custom.outcome === 'static_vectorized_unverified' ? ' (vectorized, not runtime-tested)' : ' (REJECTED)'}` : 'no rewrite'} />
            <div className="grid gap-5 lg:grid-cols-2">
              <AgnesPanel agnes={custom.agnes} />
              <RemarksPanel before={custom.before_remarks} after={custom.after_code ? custom.after_remarks : null} />
            </div>
            <AsmEvidence before={custom.before_asm_metrics} after={custom.after_asm_metrics} note={custom.asm_evidence_note} />
            <DecisionBar approveDisabledReason="Disabled: executing arbitrary user-provided C++ requires OS/microVM sandboxing, which this build does not have. Custom mode is static analysis only (Clang remarks)."
              canApprove={false} canRevise={cfg.constraint.trim().length > 0} canReject={false} busy={busy}
              onApprove={() => {}} onRevise={() => void analyze(cfg.constraint)} onReject={() => {}} />
          </>
        )}
        {hasRun && !isCustom && (
          <>
            <Card title="Review & Evidence"><TrustBadge trust={trust} /></Card>
            {sys && (
              <CodeDiff baseline={isNeg ? sys.negative_control_source : sys.baseline_source} baselineLabel={isNeg ? 'negative_control.hpp (read-only)' : undefined} candidate={candidateText}
                candidateLabel={proposal ? 'candidate_kernel.hpp (Agnes proposal)' : 'candidate_kernel.hpp (installed)'} />
            )}
            <div className="grid gap-5 lg:grid-cols-2">
              <AgnesPanel agnes={lastAgnes} />
              <RemarksPanel before={run?.baseline_remarks ?? baseline?.remarks.remarks ?? null} after={lastCandRemarks} />
            </div>
            <AttemptTrace run={run} />
            <div id="benchmarks"><BenchmarkTable run={run} bench={bench} baselineBench={baseline?.timing} mode={mode} workload={shownWorkload} source={benchSource}
              baselineRemarks={run?.baseline_remarks ?? baseline?.remarks.remarks ?? null} candidateRemarks={lastCandRemarks} candidateCode={run?.candidate_code} /></div>
            <DecisionBar
              canApprove={canApprove(trust) && phase === 'review'}
              canRevise={cfg.constraint.trim().length > 0 && (phase === 'review' || phase === 'done')}
              canReject={!!run && (phase === 'review' || phase === 'done')}
              rejectLabel={phase === 'done' ? 'Reset to Stub' : undefined}
              busy={busy}
              onApprove={(t) => void approve(t)}
              onRevise={() => void analyze(cfg.constraint)}
              onReject={(r) => void reject(r)}
            />
            {exec && <FinalOutputCard exec={exec} run={run} />}
          </>
        )}
        {hasRun && <SimulatorLauncher original={isCustom ? custom?.before_code : isNeg ? sys?.negative_control_source : sys?.baseline_source} optimized={isCustom ? custom?.after_code : isNeg ? null : candidateText} />}
      </section>
      </main>
      {logOpen && <FailureLog data={failures} onClose={() => setLogOpen(false)} onRefresh={() => void loadFailures()} />}
    </div>
    </MotionConfig>
  )
}
