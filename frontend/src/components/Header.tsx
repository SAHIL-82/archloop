import { AnimatePresence, motion } from 'motion/react'
import { Cpu, Moon, Sun } from 'lucide-react'
import type { SystemInfo } from '../api/types'
import type { Theme } from '../lib/theme'
import { scrollToId } from '../lib/scroll'
import { useScrollSpy } from '../lib/useScrollSpy'

const SECTIONS = [
  { id: 'showcase', label: 'Showcase' },
  { id: 'workbench', label: 'Workbench' },
  { id: 'benchmarks', label: 'Benchmarks' },
]

function hostLabel(h: SystemInfo['host'] | undefined): string {
  if (!h) return 'Detecting…'
  const arm = /arm|aarch/i.test(h.arch)
  if (arm) return h.os === 'Darwin' ? 'M-Series · ARM64' : 'ARM64 · NEON'
  return `x86-64 · ${h.simd.split(/[\s(]/)[0] || 'SIMD'}`
}

export function Header({ sys, failureTotal, onOpenLog, theme, onToggleTheme }: {
  sys: SystemInfo | null; failureTotal: number | null; onOpenLog: () => void; theme: Theme; onToggleTheme: () => void
}) {
  const active = useScrollSpy(SECTIONS.map((s) => s.id))
  const h = sys?.host
  const go = (id: string) => { if (!scrollToId(id)) scrollToId('workbench') }
  const link = 'relative whitespace-nowrap rounded-full px-3.5 py-1.5 text-sm font-medium transition-colors'
  return (
    <header className="sticky top-0 z-30 h-16 bg-gradient-to-b from-bg via-bg/80 to-transparent backdrop-blur-sm">
      <div className="mx-auto grid h-full max-w-[1400px] grid-cols-[1fr_auto_1fr] items-center gap-4 px-6">
        <a href="#showcase" onClick={(e) => { e.preventDefault(); go('showcase') }} className="flex w-fit items-center rounded-md text-ink" translate="no" aria-label="ArchLoop — back to showcase">
          <span className="text-lg font-black uppercase leading-none tracking-[-0.045em]">Arch<span className="text-accent">Loop</span></span>
        </a>
        <nav aria-label="Primary" className="flex items-center gap-1 rounded-full border border-ink/10 bg-ink/[0.04] px-2 py-1.5 backdrop-blur-xl">
          {SECTIONS.map((s) => (
            <a key={s.id} href={`#${s.id}`} onClick={(e) => { e.preventDefault(); go(s.id) }} aria-current={active === s.id ? 'true' : undefined}
              className={`${link} ${active === s.id ? 'text-ink' : 'text-body hover:text-ink'}`}>
              {active === s.id && <motion.span layoutId="nav-pill" aria-hidden="true" className="absolute inset-0 -z-10 rounded-full bg-ink/10 shadow-[inset_0_0_0_1px_rgb(255_255_255/0.06)]" transition={{ type: 'spring', stiffness: 420, damping: 34 }} />}
              {s.label}
            </a>
          ))}
          <button type="button" onClick={onOpenLog} className={`${link} text-body hover:text-ink`}>Failure Log</button>
        </nav>
        <div className="flex items-center justify-end gap-2.5">
          <span className="hidden items-center gap-1.5 whitespace-nowrap rounded-full border border-ink/10 px-3 py-1.5 font-mono text-xs text-body xl:inline-flex"
            title={h ? `Host: ${h.os} ${h.arch} · ${h.physical_cores}P/${h.logical_cores}L cores · ${h.simd} · ${h.cache_line_bytes} B cache line` : 'Detecting host…'}>
            <Cpu size={13} aria-hidden="true" />{hostLabel(h)}
          </span>
          <button type="button" onClick={onToggleTheme} aria-label={theme === 'dark' ? 'Switch to Studio Light theme' : 'Switch to Stealth Dark theme'} className="btn btn-secondary btn-sm size-8 shrink-0 !px-0 rounded-full">
            <AnimatePresence mode="wait" initial={false}>
              <motion.span key={theme} initial={{ rotate: -80, opacity: 0 }} animate={{ rotate: 0, opacity: 1 }} exit={{ rotate: 80, opacity: 0 }} transition={{ duration: 0.18 }} className="flex">
                {theme === 'dark' ? <Sun size={16} aria-hidden="true" /> : <Moon size={16} aria-hidden="true" />}
              </motion.span>
            </AnimatePresence>
          </button>
          <button type="button" onClick={onOpenLog} aria-label={`${failureTotal ?? 'Unknown number of'} logged failures — open Failure Log`}
            className={`hidden rounded-full px-2 py-0.5 font-mono text-xs tabular-nums sm:inline ${failureTotal ? 'bg-accent/15 text-accent-hi' : 'bg-ink/10 text-body'}`}>
            {failureTotal ?? '—'}
          </button>
          <button type="button" onClick={() => go('workbench')} className="hidden whitespace-nowrap rounded-full bg-ink px-4 py-1.5 text-sm font-semibold text-bg transition-opacity hover:opacity-85 md:inline-block">
            Open Workbench
          </button>
        </div>
      </div>
    </header>
  )
}
