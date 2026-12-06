import type {
  BaselineResp, CustomCppResp, ExecuteResp, FailuresResp, RejectResp, Run, SystemInfo,
} from './types'

export const API_BASE = 'http://127.0.0.1:8000'

export class ApiError extends Error {
  status: number | null
  endpoint: string
  detail: string[]
  raw: string
  constructor(message: string, endpoint: string, status: number | null, detail: string[], raw: string) {
    super(message)
    this.name = 'ApiError'
    this.endpoint = endpoint
    this.status = status
    this.detail = detail
    this.raw = raw
  }
}

async function request<T>(method: 'GET' | 'POST', path: string, body?: unknown): Promise<T> {
  const endpoint = `${method} ${path}`
  let res: Response
  try {
    res = await fetch(API_BASE + path, {
      method,
      headers: body ? { 'Content-Type': 'application/json' } : undefined,
      body: body ? JSON.stringify(body) : undefined,
    })
  } catch (e) {
    throw new ApiError(
      `Cannot reach backend at ${API_BASE}. Is uvicorn running (and is this page served from http://localhost:5173)?`,
      endpoint, null, [], String(e),
    )
  }
  const text = await res.text()
  let json: unknown = null
  try { json = text ? JSON.parse(text) : null } catch { /* handled below */ }
  if (!res.ok) {
    const j = (json ?? {}) as { error?: unknown; detail?: unknown }
    const detail = Array.isArray(j.detail) ? j.detail.map(String) : j.detail ? [String(j.detail)] : []
    throw new ApiError(
      typeof j.error === 'string' ? j.error : `HTTP ${res.status}`, endpoint, res.status, detail, text.slice(0, 8000),
    )
  }
  if (json === null) throw new ApiError('Backend returned a non-JSON response', endpoint, res.status, [], text.slice(0, 2000))
  return json as T
}

export interface Selection { target_id: string; purpose: string; workload: string }

export const api = {
  system: () => request<SystemInfo>('GET', '/api/system'),
  baseline: (s: Selection) => request<BaselineResp>('POST', '/api/baseline', s),
  optimize: (s: Selection & { user_constraint?: string; simulate_429: boolean }) =>
    request<Run>('POST', '/api/optimize', s),
  customCpp: (s: { target_id: string; purpose: string; code: string; user_constraint?: string }) =>
    request<CustomCppResp>('POST', '/api/custom_cpp', s),
  execute: (workload: string, threshold: number) =>
    request<ExecuteResp>('POST', '/api/execute', { workload, threshold }),
  reject: (run_id: string | null, reason: string | null) =>
    request<RejectResp>('POST', '/api/reject', { run_id, reason }),
  failures: () => request<FailuresResp>('GET', '/api/failures'),
  failuresDownload: () => request<FailuresResp>('GET', '/api/failures?format=download'),
}

export function toApiError(e: unknown, fallbackEndpoint: string): ApiError {
  return e instanceof ApiError ? e : new ApiError(String(e), fallbackEndpoint, null, [], '')
}
