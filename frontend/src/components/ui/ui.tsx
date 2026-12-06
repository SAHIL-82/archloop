import { useState, type ReactNode } from 'react'
import type { ApiError } from '../../api/client'

export function Card({ title, right, children, className = '' }: {
  title?: string; right?: ReactNode; children: ReactNode; className?: string
}) {
  return (
    <section className={`surface rounded-xl border border-line bg-card ${className}`}>
      {title && (
        <header className="flex min-h-11 flex-wrap items-center justify-between gap-2 border-b border-line px-5 py-2.5 sm:px-6">
          <h2 className="eyebrow">{title}</h2>
          {right}
        </header>
      )}
      <div className="p-5 sm:p-6">{children}</div>
    </section>
  )
}

export const Mono = ({ children, className = '' }: { children: ReactNode; className?: string }) => (
  <span className={`font-mono tabular-nums ${className}`}>{children}</span>
)

type Tone = 'pass' | 'warn' | 'bad' | 'neutral'
const TONES: Record<Tone, string> = {
  pass: 'border-pass/40 bg-pass/10 text-pass',
  warn: 'border-warn/40 bg-warn/10 text-warn',
  bad: 'border-accent/50 bg-accent/10 text-accent-hi',
  neutral: 'border-line-strong bg-ink/5 text-ink',
}
export const Badge = ({ tone = 'neutral', children, className = '' }: { tone?: Tone; children: ReactNode; className?: string }) => (
  <span className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-medium ${TONES[tone]} ${className}`}>
    {children}
  </span>
)

export interface BannerInfo { title: string; endpoint?: string; status?: number | null; message: string; detail?: string[]; raw?: string }

export const bannerFromError = (title: string, e: ApiError): BannerInfo => ({
  title, endpoint: e.endpoint, status: e.status, message: e.message, detail: e.detail, raw: e.raw,
})

export function ErrorBanner({ info, onDismiss, tone = 'bad' }: { info: BannerInfo; onDismiss?: () => void; tone?: Tone }) {
  const [open, setOpen] = useState(false)
  return (
    <div role="alert" className={`rounded-lg border px-4 py-3 text-sm ${TONES[tone]}`}>
      <div className="flex items-start justify-between gap-3">
        <div className="min-w-0">
          <div className="font-semibold">{info.title}</div>
          <div className="mt-0.5 text-ink [overflow-wrap:anywhere]">{info.message}</div>
          {info.detail && info.detail.length > 0 && (
            <ul className="mt-1 list-disc pl-5 text-ink">{info.detail.map((d, i) => <li key={i}>{d}</li>)}</ul>
          )}
          <div className="mt-1 font-mono text-xs text-body">
            {info.endpoint}{info.status != null ? ` · HTTP ${info.status}` : ''}
          </div>
          {info.raw && (
            <>
              <button type="button" aria-expanded={open} className="mt-1 rounded-sm text-xs underline underline-offset-2" onClick={() => setOpen(!open)}>
                {open ? 'Hide' : 'Show'} raw details
              </button>
              {open && <pre className="scroll-contain mt-1 max-h-48 overflow-auto rounded bg-bg p-2 font-mono text-xs text-ink whitespace-pre-wrap [overflow-wrap:anywhere]">{info.raw}</pre>}
            </>
          )}
        </div>
        {onDismiss && <button type="button" aria-label="Dismiss" className="btn btn-ghost btn-sm" onClick={onDismiss}><span aria-hidden="true">✕</span></button>}
      </div>
    </div>
  )
}
