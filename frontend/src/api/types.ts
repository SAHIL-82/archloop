export interface Host {
  os: string
  arch: string
  logical_cores: number
  physical_cores: number
  cache_line_bytes: number
  simd: string
}
export interface Target {
  id: string
  label: string
  class: string
  arch: string
  simd: string
  cache_line_bytes: number
  flags: string[]
  constraints?: string
}
export interface Purpose { id: string; label: string; guidance: string }
export interface SystemInfo {
  host: Host
  targets: Record<string, Target>
  purposes: Record<string, Purpose>
  workloads: string[]
  target_modes: Record<string, 1 | 2>
  baseline_source: string
  candidate_source: string
  negative_control_source: string
  custom_cpp_sample: string
  custom_cpp_max_bytes: number
}
export interface AsmCounts { instructions: number; conditional_branches: number; simd_ops: number }
export interface AsmMetrics {
  elements_per_iteration: number
  function: AsmCounts
  hot_loop: AsmCounts | null
  mca: { total_cycles: number; ipc: number; block_rthroughput: number; iterations: number; cpu: string } | null
}
export interface CustomCppResp {
  before_asm_metrics: AsmMetrics | null
  after_asm_metrics: AsmMetrics | null
  asm_evidence_note: string
  run_id: string
  badge: string
  execution_disabled: boolean
  semantic_drift_warning: string[]
  outcome: string
  before_code: string
  after_code: string | null
  before_remarks: Remark[]
  after_remarks: Remark[]
  attempts: { attempt: number; status?: string; error?: string; usage?: Usage }[]
  agnes: AgnesOut | null
  flags: string[]
  final_attempt?: number
  error?: string
}
export interface Remark { file: string; line: number; kind: 'vectorized' | 'missed' | 'analysis'; message: string }
export interface RemarksResult {
  kernel: string
  ok: boolean
  flags: string[]
  remarks: Remark[]
  vectorized: boolean
  compile_errors: string
}
export interface Bench {
  ok: boolean
  error?: string
  median_ms?: Record<string, number>
  speedup?: Record<string, number>
}
export interface BaselineResp {
  target_id: string
  workload: string
  mode: 1 | 2
  host: Host
  remarks: RemarksResult
  timing: Bench | null
  timing_note?: string
  build?: { ok: boolean; errors: string }
}
export interface Usage {
  model: string
  prompt_tokens: number
  completion_tokens: number
  latency_ms: number
  approx_cost_usd: number
  retries: number
  backoff_s: number[]
}
export interface AgnesOut {
  diagnosis: string
  strategy: string
  hardware_levers: string[]
  assumptions: string[]
  limitations: string[]
  is_vectorizable: boolean
}
export interface VerifierReport { cases: Record<string, string>; passed: boolean }
export interface Attempt {
  attempt?: number
  stage?: string
  status?: string
  error?: string
  usage?: Usage
  agnes?: AgnesOut
  verifier?: VerifierReport | null
  candidate_remarks?: Remark[]
  benchmark?: Bench | null
  timing_note?: string
}
export interface Run {
  run_id: string
  ts: string
  target_id: string
  purpose: string
  workload: string
  user_constraint: string | null
  simulate_429: boolean
  mode: 1 | 2
  host: Host
  attempts: Attempt[]
  outcome: string
  max_attempts: number
  baseline_remarks?: Remark[]
  candidate_code?: string
  benchmark?: Bench | null
  candidate_modified?: boolean
  final_attempt?: number
  error?: string
  note?: string
  detected_non_vectorizable?: boolean
}
export interface ExecResult {
  ok: boolean
  error?: string
  valid_count?: number
  sum_readings?: number
  max_reading?: number
  wall_ms?: number
}
export interface ExecuteResp {
  workload: string
  threshold: number
  ts: string
  host: Host
  baseline: ExecResult
  candidate: ExecResult
  results_match: boolean
  aggregate_result: { valid_count?: number; sum_readings?: number; max_reading?: number }
}
export interface FailureRec {
  timestamp_utc: string
  run_id: string | null
  stage: string
  workload: string | null
  target_id: string | null
  purpose: string | null
  attempt_number: number | null
  error_code: string
  summary: string
  raw_details: string
  tokens_used: number | null
  approx_cost_usd: number | null
}
export interface FailuresResp {
  total: number
  counts_by_stage: Record<string, number>
  failures: FailureRec[]
}
export interface RejectResp { restored: boolean; rebuild_ok: boolean; record: FailureRec }
