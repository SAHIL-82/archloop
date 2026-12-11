import { API_BASE, ApiError } from '../../api/client'

export interface Calibration {
  host: string; mode: string; date: string; kernels: number
  mape_l1_compute_pct: number; mape_all_pct: number; kendall_tau: number
  directional_correct: number; directional_pairs: number; cyclone_mape_l1_compute_pct: number | null
}
export interface Profile {
  id: string; vendor: string; core: string; isa: string; peak_ghz: number; sustained_ghz: number | null
  reference: boolean; calibration_status: string; calibration: Calibration | null
  arch_group: string; provenance: string
}
export interface ProfilesResp { families: { name: string; profiles: Profile[] }[]; coming_soon: string[] }

export interface TimelineEvent { c: number; kind: string; seq: number; pipe?: number; latency?: number; reason?: string }
export interface Pipeline {
  cycles_per_iter: number; sim_cycles_per_iter: number; ipc: number; instructions: number
  bottleneck: string; bounds: Record<string, number>; critical_chain: string[]
  ports: { id: string; kind: string; pressure_pct: number }[]
  stalls: Record<string, number>; unmodeled: string[]
  timeline: { instructions: { seq: number; text: string }[]; events: TimelineEvent[] }
}
export interface Roofline { regime: string; attainable_gflops: number; dram_gb_per_s: number }
export interface Advisory {
  kind: string; severity: 'warning' | 'info'; message: string; fix: string | null; cycles: number
  side?: 'before' | 'after' | 'both'
}
/** Something the model approximated for this kernel (nested loop, assumed element count, ...). */
export interface Approximation {
  code: string; severity: 'warning' | 'info'; message: string; side?: 'before' | 'after' | 'both'
}
export type Side = 'before' | 'after'
export interface OryonSettings {
  clock_mode: 'boost_1c' | 'all_core_peak' | 'sustained_ultrabook'
  abi: 'classic_arm64' | 'arm64ec'
  large_pages: boolean
}
export interface HazardBadge {
  code: string; title: string; severity: 'warning' | 'info'; message: string; fix: string | null; cycles: number
  side: Side | 'both'
}
export interface Gauge { entries: number; peak: number }
export interface Structures { rob: Gauge; reservation_stations: (Gauge & { name: string })[]; ldq: Gauge; stq: Gauge }
export interface ErrorBand { regime: string; label: string; error_pct: [number, number] }
export interface AbiReport {
  neon_registers_available: number; neon_registers_used_in_loop: number; gprs_available: number
  gprs_used_in_loop: number; register_tile_pressure: boolean; indirect_call_sites: number
  icall_check_cycles_per_call_estimate: number
}
export interface OryonBlock {
  label: string; clock_mode: string; clock_ghz: number; abi: string; page_size_kib: number
  regime: string; error_budget: ErrorBand & { bands: ErrorBand[]; source: string }
  calibration_disclosure: string[]; disclosures: { code: string; note: string }[]
  structures: Record<Side, Structures>; hazards: HazardBadge[]
  abi_report: Record<Side, AbiReport> | null; ns_per_iter: Record<Side, number>
}
export interface CompareResp {
  profile: string; mode: Mode
  speedup_range: [number, number]; speedup_band_pct: number; speedup_band_source: string
  directional_confidence: 'High' | 'Medium' | 'WithinNoise'; direction: 'faster' | 'slower' | 'same'
  bottleneck_before: string; bottleneck_after: string
  /** Apple profiles only: null for x86-64. */
  cyclone_baseline_comparison: { implied_speedup: number; overprediction_pct_original: number; overprediction_pct_optimized: number } | null
  calibration_summary: Calibration | null; calibration_note: string; functional_status: string
  memory_warnings: string[]; roofline: { before: Roofline; after: Roofline } | null
  entry: { original: string | null; optimized: string | null }
  pipelines: { before: Pipeline; after: Pipeline }
  /** Present for x86-64 and Snapdragon profiles; absent for Apple. */
  arch?: 'x86_64' | 'aarch64'
  calibration_badge?: string
  advisories?: Advisory[]
  /** Absent when the model made no approximation. */
  approximations?: Approximation[]
  /** Present for Snapdragon only. */
  family?: 'snapdragon'
  oryon?: OryonBlock
}
export type Mode = 'peak' | 'sustained'

async function request<T>(path: string, body?: unknown): Promise<T> {
  const endpoint = `${body ? 'POST' : 'GET'} ${path}`
  let res: Response
  try {
    res = await fetch(API_BASE + path, body
      ? { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }
      : undefined)
  } catch (e) {
    throw new ApiError(`Cannot reach backend at ${API_BASE}`, endpoint, null, [], String(e))
  }
  const text = await res.text()
  let json: unknown = null
  try { json = JSON.parse(text) } catch { /* handled below */ }
  if (!res.ok || json === null) {
    const message = (json as { error?: unknown } | null)?.error
    throw new ApiError(typeof message === 'string' ? message : `HTTP ${res.status}`, endpoint, res.status, [], text.slice(0, 8000))
  }
  return json as T
}

export const simulatorApi = {
  profiles: () => request<ProfilesResp>('/api/simulator/profiles'),
  compare: (body: {
    profile_id: string; original_cpp: string; optimized_cpp: string
    working_set_bytes: number; mode: Mode; work_per_iter?: [number, number]
  } & Partial<OryonSettings>) => request<CompareResp>('/api/simulator/compare', body),
}
