import type { Trust } from '../lib/trust'
import { Badge } from './ui/ui'

export function TrustBadge({ trust }: { trust: Trust }) {
  const tone = trust.kind === 'validated' ? 'pass' : trust.kind === 'rejected' ? 'bad' : trust.kind === 'none' ? 'neutral' : 'warn'
  return (
    <div className="flex flex-wrap items-center gap-3" aria-live="polite">
      <Badge tone={tone} className="px-3 py-1 text-sm">
        {trust.kind === 'validated' ? '✓' : trust.kind === 'rejected' ? '✕' : trust.kind === 'none' ? '' : '!'} {trust.label}
      </Badge>
      <span className="text-sm text-body">{trust.detail}</span>
    </div>
  )
}
