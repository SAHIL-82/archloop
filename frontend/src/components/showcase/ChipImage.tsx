import { useState } from 'react'
import type { TargetArt } from './targets'

/** Studio chip image with rim glow + soft contact shadow. Falls back to a metallic plate: never a broken-image icon. */
export function ChipImage({ art, glow = true, label = true, className = '' }: { art: TargetArt; glow?: boolean; label?: boolean; className?: string }) {
  const [failed, setFailed] = useState(false)
  if (failed) {
    return (
      <div role="img" aria-label={art.name} className={`flex items-center justify-center rounded-2xl text-center text-[11px] font-bold uppercase tracking-widest ${className}`}
        style={{ background: 'linear-gradient(135deg, var(--t-chip-hi), var(--t-chip-mid) 55%, var(--t-chip-lo))', color: 'var(--t-chip-sub)', boxShadow: `0 0 24px ${art.rim}44` }}>
        {label ? art.name : ''}
      </div>
    )
  }
  return (
    <img src={art.image} alt={art.name} draggable={false} onError={() => setFailed(true)} decoding="async"
      className={`select-none object-contain ${className}`}
      style={{ filter: glow ? `drop-shadow(0 0 14px ${art.rim}44) drop-shadow(0 22px 26px var(--t-shadow-chip))` : undefined }} />
  )
}
