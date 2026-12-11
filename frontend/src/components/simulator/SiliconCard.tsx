import { Badge, Card, Mono } from '../ui/ui'
import type { Advisory, Approximation, CompareResp } from './api'
import { ErrorBudget, HazardBadges } from './OryonPanels'

function verdict(r: CompareResp) {
  if (r.directional_confidence === 'WithinNoise') return { tone: 'neutral' as const, text: 'Within Modeling Noise' }
  const way = r.direction === 'slower' ? 'expected slower' : 'expected faster'
  const tone = r.direction === 'slower' ? 'bad' as const : r.directional_confidence === 'High' ? 'pass' as const : 'warn' as const
  return { tone, text: `${r.directional_confidence} — ${way}` }
}

const pct = (n: number) => `${Math.round(n)}%`

const SIDES = { before: 'original', after: 'optimized', both: 'both' }

function Advisories({ items }: { items: Advisory[] }) {
  return (
    <div className="rounded-lg border border-line bg-raised p-4">
      <p className="eyebrow mb-1.5">x86 load/store &amp; memory advisories</p>
      {items.length === 0 && <p className="text-sm text-mute">None for these kernels.</p>}
      <ul className="max-h-64 space-y-2 overflow-y-auto">
        {items.map((a) => (
          <li key={`${a.side}-${a.kind}-${a.message}`} className="text-xs text-body">
            <Badge tone={a.severity === 'warning' ? 'warn' : 'neutral'} className="mr-1.5">{a.kind.replaceAll('_', ' ')}</Badge>
            {a.side && <span className="mr-1.5 text-mute">{SIDES[a.side]}</span>}
            <span className="break-words">{a.message}</span>
            {a.cycles > 0 && <Mono className="ml-1 text-ink">({a.cycles} cycles)</Mono>}
            {a.fix && <span className="block text-mute">Fix: {a.fix}</span>}
          </li>
        ))}
      </ul>
    </div>
  )
}

function Approximations({ items }: { items: Approximation[] }) {
  return (
    <div className="mt-3 rounded-lg border border-line bg-raised p-4">
      <p className="eyebrow mb-1.5">Model approximations</p>
      <ul className="space-y-1.5">
        {items.map((a) => (
          <li key={`${a.side}-${a.code}-${a.message}`} className="text-xs text-body">
            <Badge tone={a.severity === 'warning' ? 'warn' : 'neutral'} className="mr-1.5">{a.code.replaceAll('_', ' ').toLowerCase()}</Badge>
            {a.side && a.side !== 'both' && <span className="mr-1.5 text-mute">{SIDES[a.side]}</span>}
            <span className="break-words">{a.message}</span>
          </li>
        ))}
      </ul>
    </div>
  )
}

export function SiliconCard({ result }: { result: CompareResp }) {
  const v = verdict(result)
  const [low, high] = result.speedup_range
  const cal = result.calibration_summary
  const stock = result.cyclone_baseline_comparison
  return (
    <Card title="Verification Card — Static Prediction" right={<Badge>functional: {result.functional_status.replace('_', ' ')}</Badge>}>
      <div className="grid gap-5 sm:grid-cols-3">
        <div>
          <p className="eyebrow mb-1.5">Directional verdict</p>
          <Badge tone={v.tone} className="text-sm">{v.text}</Badge>
        </div>
        <div>
          <p className="eyebrow mb-1">Estimated speedup range</p>
          <Mono className="text-2xl font-bold text-ink">{low}× – {high}×</Mono>
          <p className="mt-0.5 text-xs text-mute">±{result.speedup_band_pct}%: {result.speedup_band_source}</p>
        </div>
        <div>
          <p className="eyebrow mb-1.5">Bottleneck shift</p>
          <Mono className="text-sm text-ink">{result.bottleneck_before} → {result.bottleneck_after}</Mono>
          {result.roofline && (
            <p className="mt-0.5 font-mono text-xs text-mute">{result.roofline.before.regime} → {result.roofline.after.regime}</p>
          )}
        </div>
      </div>

      <div className="mt-5 grid gap-3 lg:grid-cols-2">
        <div className="rounded-lg border border-line bg-raised p-4">
          <p className="eyebrow mb-1.5">Real hardware calibration</p>
          {cal ? (
            <>
              <Badge tone="pass">
                {cal.host}: {pct(cal.mape_l1_compute_pct)} measured MAPE
                {cal.cyclone_mape_l1_compute_pct != null && ` vs stock LLVM ${pct(cal.cyclone_mape_l1_compute_pct)}`}
              </Badge>
              <p className="mt-2 text-xs text-body">
                L1 compute kernels ({pct(cal.mape_all_pct)} over all {cal.kernels}) · Kendall’s tau {cal.kendall_tau.toFixed(2)} ·
                faster version right on {cal.directional_correct}/{cal.directional_pairs} pairs · {cal.mode}, {cal.date}
              </p>
            </>
          ) : (
            <>
              <Badge tone="warn">{result.calibration_badge ?? 'Uncalibrated profile'}</Badge>
              <p className="mt-2 text-xs text-body">
                No hardware measurements exist for this processor.
                {result.arch === 'x86_64' && ' Figures come from public specifications and uops.info tables.'}
              </p>
            </>
          )}
        </div>
        {stock ? (
          <div className="rounded-lg border border-line bg-raised p-4">
            <p className="eyebrow mb-1.5">Stock LLVM CycloneModel</p>
            <p className="text-sm text-ink">
              Implies <Mono>{stock.implied_speedup}×</Mono>. Its cycle counts differ from this model by{' '}
              <Mono>{stock.overprediction_pct_original > 0 ? '+' : ''}{stock.overprediction_pct_original}%</Mono> before and{' '}
              <Mono>{stock.overprediction_pct_optimized > 0 ? '+' : ''}{stock.overprediction_pct_optimized}%</Mono> after.
            </p>
            <p className="mt-1 text-xs text-mute">LLVM schedules recent Apple cores with a 2013 A7 model.</p>
          </div>
        ) : result.oryon ? (
          <HazardBadges items={result.oryon.hazards} />
        ) : (
          <Advisories items={result.advisories ?? []} />
        )}
      </div>

      {result.oryon && <ErrorBudget oryon={result.oryon} />}

      {!!result.approximations?.length && <Approximations items={result.approximations} />}

      {!result.advisories && result.memory_warnings.length > 0 && (
        <p className="mt-3 text-sm text-warn">{result.memory_warnings.join(', ')}</p>
      )}
      <p className="mt-3 text-xs text-mute">{result.calibration_note}</p>
    </Card>
  )
}
