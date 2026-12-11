import { Badge, Bar, Mono, Toggle } from '../ui/ui'
import type { HazardBadge, OryonBlock, OryonSettings, Structures } from './api'

const SIDES = { before: 'original', after: 'optimized', both: 'both' }

export function RegimeControls({ value, onChange }: { value: OryonSettings; onChange: (s: OryonSettings) => void }) {
  return (
    <>
      <Toggle label="Clock Mode" value={value.clock_mode} onChange={(clock_mode) => onChange({ ...value, clock_mode })}
        options={[
          { value: 'boost_1c', label: '4.0 GHz Boost' },
          { value: 'all_core_peak', label: '3.4 GHz All-Core' },
          { value: 'sustained_ultrabook', label: '2.7 GHz Sustained' },
        ]} />
      <Toggle label="ABI" value={value.abi} onChange={(abi) => onChange({ ...value, abi })}
        options={[{ value: 'classic_arm64', label: 'Classic ARM64' }, { value: 'arm64ec', label: 'ARM64EC' }]} />
      <Toggle label="Windows Page Size" value={value.large_pages ? 'large' : 'small'}
        onChange={(v) => onChange({ ...value, large_pages: v === 'large' })}
        options={[{ value: 'small', label: '4 KB' }, { value: 'large', label: '2 MB Large Pages' }]} />
    </>
  )
}

export function HazardBadges({ items }: { items: HazardBadge[] }) {
  return (
    <div className="rounded-lg border border-line bg-raised p-4">
      <p className="eyebrow mb-1.5">Oryon hazards</p>
      {items.length === 0 && <p className="text-sm text-mute">None for these kernels.</p>}
      <ul className="max-h-64 space-y-2 overflow-y-auto">
        {items.map((h) => (
          <li key={`${h.code}-${h.side}-${h.message}`} className="text-xs text-body">
            <Badge tone={h.severity === 'warning' ? 'warn' : 'neutral'} className="mr-1.5">{h.title}</Badge>
            <span className="mr-1.5 text-mute">{SIDES[h.side]}</span>
            <span className="break-words">{h.message}</span>
            {h.cycles > 0 && <Mono className="ml-1 text-ink">({h.cycles} cycles)</Mono>}
            {h.fix && <span className="block text-mute">Fix: {h.fix}</span>}
          </li>
        ))}
      </ul>
    </div>
  )
}

export function ErrorBudget({ oryon }: { oryon: OryonBlock }) {
  const abi = oryon.abi_report?.after
  const [low, high] = oryon.error_budget.error_pct
  return (
    <div className="mt-3 rounded-lg border border-line bg-raised p-4">
      <p className="eyebrow mb-1.5">Error budget — estimated, not measured on hardware</p>
      <p className="text-sm text-ink">
        {oryon.error_budget.label}: <Mono>~{low}%–{high}%</Mono> expected error
      </p>
      <table className="mt-2 w-full text-xs">
        <tbody>
          {oryon.error_budget.bands.map((b) => {
            const active = b.regime === oryon.regime
            return (
              <tr key={b.regime} aria-current={active || undefined} className={active ? 'bg-warn/10 text-ink' : 'text-mute'}>
                <td className="rounded-l px-2 py-0.5">{active ? '▸ ' : ''}{b.label}</td>
                <td className="rounded-r px-2 py-0.5 text-right font-mono">~{b.error_pct[0]}%–{b.error_pct[1]}%</td>
              </tr>
            )
          })}
        </tbody>
      </table>
      {abi && (
        <p className="mt-2 text-xs text-body">
          ARM64EC (optimized): {abi.neon_registers_used_in_loop}/{abi.neon_registers_available} NEON and{' '}
          {abi.gprs_used_in_loop}/{abi.gprs_available} integer registers in the loop
          {abi.register_tile_pressure && ' — register pressure'}
          {abi.indirect_call_sites > 0
            && ` · ${abi.indirect_call_sites} checked indirect call(s), ~${abi.icall_check_cycles_per_call_estimate} cycles each (estimate, not timed)`}
        </p>
      )}
      <ul className="mt-2 list-disc pl-5 text-xs text-mute">
        {oryon.calibration_disclosure.map((d) => <li key={d}>{d}</li>)}
        {oryon.disclosures.map((d) => <li key={d.code} className="text-warn">{d.note}</li>)}
      </ul>
    </div>
  )
}

const POOLS: Record<string, string> = { ixu: 'IXU', vxu: 'VXU', lsu: 'LSU' }

/** Highest occupancy the simulation reached in each out-of-order structure. */
export function StructureGauges({ structures }: { structures: Structures }) {
  const gauges = [
    { label: 'ROB (flat)', ...structures.rob },
    ...structures.reservation_stations.map((r) => ({ label: `RS ${POOLS[r.name] ?? r.name}`, entries: r.entries, peak: r.peak })),
    { label: 'LDQ', ...structures.ldq },
    { label: 'STQ', ...structures.stq },
  ]
  return (
    <div className="mt-5">
      <p className="eyebrow mb-1.5">Out-of-order structures — peak / entries</p>
      <div className="grid gap-x-5 gap-y-1 lg:grid-cols-3">
        {gauges.map((g) => (
          <Bar key={g.label} label={g.label} value={g.peak} max={g.entries} text={`${g.peak}/${g.entries}`} textWidth="w-16" />
        ))}
      </div>
    </div>
  )
}
