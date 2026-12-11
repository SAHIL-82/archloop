import { useEffect, useState } from 'react'
import { toApiError } from '../../api/client'
import { type BannerInfo, bannerFromError, Card, ErrorBanner } from '../ui/ui'
import { type CompareResp, type Mode, type OryonSettings, type ProfilesResp, simulatorApi } from './api'
import { PipelineView } from './PipelineView'
import { ProcessorBar, WORKING_SETS } from './ProcessorBar'
import { SiliconCard } from './SiliconCard'

function SimulatorPanel({ original, optimized }: { original: string; optimized: string }) {
  const [profiles, setProfiles] = useState<ProfilesResp | null>(null)
  const [profileId, setProfileId] = useState('')
  const [workingSet, setWorkingSet] = useState(WORKING_SETS[0].bytes)
  const [mode, setMode] = useState<Mode>('peak')
  const [oryon, setOryon] = useState<OryonSettings>({ clock_mode: 'boost_1c', abi: 'classic_arm64', large_pages: false })
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<BannerInfo | null>(null)
  const [work, setWork] = useState({ original: '', optimized: '' })
  // A result is shown only while the inputs that produced it are still current.
  const [done, setDone] = useState<{ key: string; result: CompareResp } | null>(null)
  const snapdragon = profiles?.families.some((f) => f.profiles.some((p) => p.id === profileId && p.arch_group === 'snapdragon'))
  const settings = snapdragon ? oryon : undefined
  const key = JSON.stringify([profileId, workingSet, snapdragon ? settings : mode, original, optimized])
  const assumedWork = !!done?.result.approximations?.some((a) => a.code === 'PER_ITERATION_ESTIMATE')
  const needsWork = !!error?.message.includes('work_per_iter') || assumedWork

  useEffect(() => {
    simulatorApi.profiles().then((p) => {
      setProfiles(p)
      const usable = p.families.flatMap((f) => f.profiles).filter((x) => !x.reference)
      // Apple Silicon stays the default: the measured profile if there is one, else the first listed.
      setProfileId((usable.find((x) => x.calibration) ?? usable.find((x) => x.arch_group === 'apple_silicon') ?? usable[0])?.id ?? '')
    }).catch((e) => setError(bannerFromError('Could not load processor profiles', toApiError(e, 'GET /api/simulator/profiles'))))
  }, [])

  async function run() {
    setBusy(true)
    setError(null)
    const counts: [number, number] = [Number(work.original), Number(work.optimized)]
    try {
      const result = await simulatorApi.compare({
        profile_id: profileId, original_cpp: original, optimized_cpp: optimized, working_set_bytes: workingSet,
        mode: settings ? 'peak' : mode, ...settings,
        work_per_iter: counts.every((n) => Number.isInteger(n) && n > 0) ? counts : undefined,
      })
      setDone({ key, result })
    } catch (e) {
      setDone(null)
      setError(bannerFromError('Simulator run failed', toApiError(e, 'POST /api/simulator/compare')))
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="space-y-5">
      <Card title="Silicon Simulator — predicts timing, runs no code">
        <ProcessorBar profiles={profiles} profileId={profileId} onProfile={setProfileId}
          workingSet={workingSet} onWorkingSet={setWorkingSet} mode={mode} onMode={setMode}
          oryon={oryon} onOryon={setOryon} />
        <div className="mt-4 flex flex-wrap items-end gap-3">
          <button type="button" className="btn btn-primary" disabled={busy || !profileId} onClick={() => void run()}>
            {busy ? 'Simulating…' : 'Test Run'}
          </button>
          {(needsWork || work.original || work.optimized) && (['original', 'optimized'] as const).map((side) => (
            <label key={side} className="text-xs text-body">
              Elements per loop iteration ({side})
              <input type="number" min={1} className="field ml-2 w-20" value={work[side]}
                onChange={(e) => setWork((w) => ({ ...w, [side]: e.target.value }))} />
            </label>
          ))}
        </div>
      </Card>
      <div aria-live="polite" className="empty:hidden">{error && <ErrorBanner info={error} onDismiss={() => setError(null)} />}</div>
      {done?.key === key && (
        <>
          <SiliconCard result={done.result} />
          <PipelineView result={done.result} />
        </>
      )}
    </div>
  )
}

export function SimulatorLauncher({ original, optimized }: { original?: string | null; optimized?: string | null }) {
  const [open, setOpen] = useState(false)
  const ready = !!original && !!optimized
  return (
    <div className="space-y-5">
      <button type="button" className="btn btn-secondary" aria-expanded={open && ready} disabled={!ready}
        title={ready ? undefined : 'Needs both an original and an optimized kernel'} onClick={() => setOpen(!open)}>
        Test Run on Silicon Sim
      </button>
      {open && ready && <SimulatorPanel original={original} optimized={optimized} />}
    </div>
  )
}
