import { Badge } from '../ui/ui'
import type { Mode, ProfilesResp } from './api'

export const WORKING_SETS = [
  { bytes: 32 * 1024, label: '32 KiB L1' },
  { bytes: 4 * 1024 * 1024, label: '4 MiB L2' },
  { bytes: 64 * 1024 * 1024, label: '64 MiB DRAM' },
]

function Toggle<T extends string | number>({ label, value, options, onChange }: {
  label: string; value: T; options: { value: T; label: string }[]; onChange: (v: T) => void
}) {
  return (
    <fieldset className="min-w-0">
      <legend className="eyebrow mb-1.5">{label}</legend>
      <div className="flex flex-wrap gap-1">
        {options.map((o) => (
          <button key={o.value} type="button" aria-pressed={o.value === value}
            className={`btn btn-sm ${o.value === value ? 'btn-primary' : 'btn-secondary'}`} onClick={() => onChange(o.value)}>
            {o.label}
          </button>
        ))}
      </div>
    </fieldset>
  )
}

export function ProcessorBar({ profiles, profileId, onProfile, workingSet, onWorkingSet, mode, onMode }: {
  profiles: ProfilesResp | null
  profileId: string; onProfile: (id: string) => void
  workingSet: number; onWorkingSet: (bytes: number) => void
  mode: Mode; onMode: (m: Mode) => void
}) {
  const families = (profiles?.families ?? [])
    .map((f) => ({ ...f, profiles: f.profiles.filter((p) => !p.reference) }))
    .filter((f) => f.profiles.length > 0)
  const selected = families.flatMap((f) => f.profiles).find((p) => p.id === profileId)
  return (
    <div className="flex flex-wrap items-start gap-x-6 gap-y-3">
      <label className="min-w-56">
        <span className="eyebrow mb-1.5 block">Processor</span>
        <select className="field w-full" value={profileId} disabled={!profiles} onChange={(e) => onProfile(e.target.value)}>
          {families.map((f) => (
            <optgroup key={f.name} label={f.name}>
              {f.profiles.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.core}{p.calibration ? ' ✓ measured' : p.arch_group === 'x86_64' ? ' · estimate' : ''}
                </option>
              ))}
            </optgroup>
          ))}
          {profiles?.coming_soon.map((name) => (
            <optgroup key={name} label={name}><option disabled>Coming Soon</option></optgroup>
          ))}
        </select>
        {selected && (
          <span className="mt-1 block font-mono text-xs text-mute">
            {selected.isa} · {mode === 'sustained' && selected.sustained_ghz ? selected.sustained_ghz : selected.peak_ghz} GHz
          </span>
        )}
        {selected?.arch_group === 'x86_64' && (
          <Badge tone="warn" className="mt-1">Model Estimate — Uncalibrated</Badge>
        )}
      </label>
      <Toggle label="Working set" value={workingSet} onChange={onWorkingSet}
        options={WORKING_SETS.map((w) => ({ value: w.bytes, label: w.label }))} />
      <Toggle label="Clock" value={mode} onChange={onMode}
        options={[{ value: 'peak', label: 'Peak' }, { value: 'sustained', label: 'Sustained' }]} />
    </div>
  )
}
