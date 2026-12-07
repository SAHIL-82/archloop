const DASH = '—'
const num = (v: number | null | undefined) => (typeof v === 'number' && Number.isFinite(v) ? v : null)

export const fmtMs = (v?: number | null) => (num(v) === null ? DASH : `${v!.toFixed(2)} ms`)
export const fmtX = (v?: number | null) => (num(v) === null ? DASH : `${v!.toFixed(2)}x`)
export const fmtMrps = (v?: number | null) => (num(v) === null ? DASH : `${Math.round(v!).toLocaleString('en-US')} M rec/s`)
export const fmtUsd = (v?: number | null) =>
  num(v) === null ? DASH : `$${v! < 0.01 ? v!.toFixed(6) : v!.toFixed(4)}`
export const fmtInt = (v?: number | null) => (num(v) === null ? DASH : v!.toLocaleString('en-US'))
export const fmtTokens = (v?: number | null) => (num(v) === null ? DASH : `${v!.toLocaleString('en-US')} tok`)
export const fmtMB = (bytes: number) => `${Math.round(bytes / 1e6)} MB`

export const WORKLOAD_N: Record<string, number> = {
  telemetry_1m: 1_000_000, telemetry_3m: 3_000_000, telemetry_5m: 5_000_000,
}
/** Million records per second for one pass over n records; null if inputs are missing. */
export function mrps(n: number | undefined, ms: number | undefined): number | null {
  if (!n || !ms || ms <= 0) return null
  return n / ms / 1000
}

export function downloadJson(name: string, data: unknown) {
  const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' })
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = name
  a.click()
  URL.revokeObjectURL(url)
}

export const fmtTime = (iso: string) => {
  const d = new Date(iso)
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleString()
}
