import { type KeyboardEvent } from 'react'
import { motion } from 'motion/react'
import { ChevronLeft, ChevronRight } from 'lucide-react'
import type { SystemInfo } from '../../api/types'
import { ChipImage } from './ChipImage'
import { artFor } from './targets'

export function ProcessorDock({ sys, ids, active, disabled, onSelect }: {
  sys: SystemInfo | null; ids: string[]; active: string; disabled: boolean; onSelect: (id: string) => void
}) {
  const step = (d: number) => { const i = ids.indexOf(active); if (i >= 0 && ids.length) onSelect(ids[(i + d + ids.length) % ids.length]) }
  const onKey = (e: KeyboardEvent) => {
    if (e.key === 'ArrowRight') { e.preventDefault(); step(1) } else if (e.key === 'ArrowLeft') { e.preventDefault(); step(-1) }
  }
  const nav = 'btn btn-secondary btn-sm size-9 shrink-0 !px-0 rounded-full bg-glass backdrop-blur'
  return (
    <div className="flex items-center gap-3">
      <button type="button" className={nav} aria-label="Previous processor" disabled={disabled || !sys} onClick={() => step(-1)}><ChevronLeft size={18} aria-hidden="true" /></button>
      <div role="radiogroup" aria-label="Target processor" onKeyDown={onKey} className="grid min-w-0 flex-1 grid-cols-2 gap-2.5 md:grid-cols-4">
        {ids.map((id) => {
          const t = sys?.targets[id]
          const art = artFor(id, t?.label)
          const on = id === active
          const mode = sys?.target_modes[id]
          return (
            <button key={id} type="button" role="radio" aria-checked={on} tabIndex={on ? 0 : -1} disabled={disabled || !sys} onClick={() => onSelect(id)}
              className={`relative flex min-w-0 items-center gap-3 rounded-xl border border-line bg-glass px-3.5 py-3 text-left backdrop-blur-md transition-colors hover:border-line-strong disabled:cursor-not-allowed disabled:opacity-60 ${on ? 'text-ink' : 'text-body'}`}>
              {on && <motion.span layoutId="dock-highlight" aria-hidden="true" className="pointer-events-none absolute -inset-px rounded-xl border-2 border-accent"
                style={{ boxShadow: `0 0 24px -4px ${art.rim}66` }} transition={{ type: 'spring', stiffness: 380, damping: 32 }} />}
              <ChipImage art={art} glow={false} label={false} className="size-10 shrink-0" />
              <span className="min-w-0 flex-1">
                <span className="flex items-center justify-between gap-2">
                  <span className="truncate text-sm font-semibold tracking-[-0.01em]">{art.name}</span>
                  {mode && <span className="shrink-0 rounded border border-line-strong px-1.5 font-mono text-[10px] leading-4 tracking-wider text-body">{mode === 1 ? 'NATIVE' : 'STATIC'}</span>}
                </span>
                <span className="block truncate font-mono text-xs tabular-nums text-mute">
                  {t ? `${t.simd} · ${t.cache_line_bytes} B line` : '—'}
                </span>
              </span>
            </button>
          )
        })}
      </div>
      <button type="button" className={nav} aria-label="Next processor" disabled={disabled || !sys} onClick={() => step(1)}><ChevronRight size={18} aria-hidden="true" /></button>
    </div>
  )
}
