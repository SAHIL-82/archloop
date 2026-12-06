import { useEffect, useLayoutEffect, useRef, useState } from 'react'
import { AnimatePresence, animate, motion, motionValue, useReducedMotion, type MotionValue } from 'motion/react'
import { ChipImage } from './ChipImage'
import { artFor } from './targets'

const TAU = Math.PI * 2
const PERIOD_S = 40 // one full orbit
const TILT = (-9 * Math.PI) / 180 // ring tilt
const wrap = (a: number) => Math.atan2(Math.sin(a), Math.cos(a))
const lerp = (a: number, b: number, t: number) => a + (b - a) * t
const ORBIT_MAX = 0.35 // largest orbiter scale (front of ring)

/** Shared stage geometry: giant spotlight chip, wide tilted ring sized so the biggest orbiter just fits the stage. */
function geom(w: number, h: number) {
  const main = Math.min(h * 0.84, w * 0.8)
  const cy = h * 0.42
  // Ring centre sits below the chip's centre: the front arc swings under the chip, the back arc hides mostly behind it,
  // so the orbiters read as a halo around the spotlight chip instead of covering it.
  return { main, cy, ringDy: main * 0.25, rx: Math.max(w / 2 - (main * ORBIT_MAX) / 2 - 6, 0), ry: h * 0.19 }
}

interface Mv { blend: MotionValue<number>; off: MotionValue<number> }

/**
 * Selected processor large in the spotlight; the other three orbit on a tilted ellipse
 * (front = bigger/sharper/above, behind = smaller/dimmer/blurred/below). One persistent element per chip,
 * so choosing an orbiter animates it from its orbit slot into the centre (and the old centre out to the ring).
 */
export function OrbitStage({ ids, labels, active, disabled, onSelect }: {
  ids: string[]; labels: Record<string, string>; active: string; disabled: boolean; onSelect: (id: string) => void
}) {
  const reduced = !!useReducedMotion()
  const root = useRef<HTMLDivElement>(null)
  const els = useRef<Record<string, HTMLButtonElement | null>>({})
  const inner = useRef<Record<string, HTMLDivElement | null>>({})
  const tip = useRef<HTMLDivElement>(null)
  const mvs = useRef<Record<string, Mv>>({})
  const size = useRef({ w: 560, h: 420 })
  const [dims, setDims] = useState({ w: 560, h: 420 })
  const clock = useRef({ t: 0, speed: 1, float: 0 })
  const paused = useRef(false)
  const hoverRef = useRef<string | null>(null)
  const pointer = useRef({ x: 0, y: 0, sx: 0, sy: 0 })
  const [hover, setHover] = useState<string | null>(null)
  const idsKey = ids.join('|')
  const first = useRef(true)
  const layoutRef = useRef<() => void>(() => {})

  // Slot assignment + spotlight handoff.
  useLayoutEffect(() => {
    for (const id of ids) mvs.current[id] ??= { blend: motionValue(id === active ? 1 : 0), off: motionValue(0) }
    const others = ids.filter((i) => i !== active)
    const spring = { type: 'spring' as const, stiffness: 70, damping: 16 }
    for (const id of ids) {
      const m = mvs.current[id]
      const isActive = id === active
      let offTarget = m.off.get()
      if (!isActive) { const k = others.indexOf(id); offTarget = m.off.get() + wrap(((k * TAU) / others.length) + 0.6 - m.off.get()) }
      if (first.current || reduced) { m.blend.set(isActive ? 1 : 0); if (!isActive) m.off.set(offTarget) }
      else { animate(m.blend, isActive ? 1 : 0, spring); if (!isActive) animate(m.off, offTarget, spring) }
    }
    first.current = false
    if (reduced) layoutRef.current()
  }, [active, idsKey, reduced]) // eslint-disable-line react-hooks/exhaustive-deps

  // Measure.
  useEffect(() => {
    const el = root.current
    if (!el) return
    const ro = new ResizeObserver(([e]) => {
      const next = { w: Math.round(e.contentRect.width), h: Math.round(e.contentRect.height) }
      size.current = next; setDims(next)
    })
    ro.observe(el)
    return () => ro.disconnect()
  }, [])

  // Pointer parallax target.
  useEffect(() => {
    if (reduced) return
    const on = (e: PointerEvent) => { pointer.current.x = (e.clientX / window.innerWidth - 0.5) * 2; pointer.current.y = (e.clientY / window.innerHeight - 0.5) * 2 }
    window.addEventListener('pointermove', on, { passive: true })
    return () => window.removeEventListener('pointermove', on)
  }, [reduced])

  // Layout + animation loop (imperative: no React renders per frame).
  useEffect(() => {
    const layout = () => {
      const { w, h } = size.current
      const { main, cy, ringDy, rx, ry } = geom(w, h)
      const p = pointer.current, c = clock.current
      const tipEl = tip.current
      let tipShown = false
      for (const id of ids) {
        const el = els.current[id], inn = inner.current[id], m = mvs.current[id]
        if (!el || !inn || !m) continue
        const blend = m.blend.get()
        const ang = c.t + m.off.get()
        const ox = Math.cos(ang) * rx, oy = Math.sin(ang) * ry
        const d = Math.sin(ang) // -1 behind .. +1 in front
        const x = ox * Math.cos(TILT) - oy * Math.sin(TILT)
        const y = ox * Math.sin(TILT) + oy * Math.cos(TILT) + ringDy
        const k = (d + 1) / 2
        const orbScale = 0.3 + (ORBIT_MAX - 0.3) * k // 30%..35%
        const orbOpacity = 0.5 + 0.5 * k
        const orbBlur = (1 - k) * 1.8
        const fx = lerp(x, 0, blend), fy = lerp(y, 0, blend)
        const s = lerp(orbScale, 1, blend)
        el.style.width = el.style.height = `${main}px`
        el.style.left = `${w / 2 - main / 2}px`; el.style.top = `${cy - main / 2}px`
        el.style.transform = `translate3d(${fx}px, ${fy}px, 0) scale(${s})`
        el.style.opacity = `${lerp(orbOpacity, 1, blend)}`
        el.style.filter = blend > 0.98 ? 'none' : `blur(${lerp(orbBlur, 0, blend)}px)`
        el.style.zIndex = blend > 0.5 ? '20' : d > 0 ? '30' : '10'
        const bl = reduced ? 0 : blend
        inn.style.transform = `perspective(900px) translateY(${Math.sin(c.float) * 7 * bl}px) rotateX(${-p.sy * 7 * bl}deg) rotateY(${p.sx * 9 * bl}deg)`
        if (tipEl && hoverRef.current === id && blend < 0.5) {
          tipShown = true
          tipEl.style.transform = `translate3d(${w / 2 + fx}px, ${cy + fy - (main * s) / 2 - 8}px, 0) translate(-50%, -100%)`
        }
      }
      if (tipEl) tipEl.style.opacity = tipShown ? '1' : '0'
    }
    layoutRef.current = layout
    layout()
    if (reduced) return
    let raf = 0, last = performance.now()
    const tick = (now: number) => {
      const dt = Math.min(now - last, 50) / 1000; last = now
      const c = clock.current, p = pointer.current
      c.speed += ((paused.current ? 0 : 1) - c.speed) * Math.min(1, dt * 5)
      c.t += dt * c.speed * (TAU / PERIOD_S)
      c.float += dt * 1.1
      p.sx += (p.x - p.sx) * Math.min(1, dt * 4); p.sy += (p.y - p.sy) * Math.min(1, dt * 4)
      layout()
      raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [ids, idsKey, reduced, dims]) // eslint-disable-line react-hooks/exhaustive-deps

  const setHovered = (id: string | null) => {
    hoverRef.current = id; paused.current = id !== null; setHover(id)
    if (reduced) layoutRef.current()
  }
  const art = artFor(active, labels[active])
  const { w, h } = dims
  const { main, cy, ringDy, rx, ry } = geom(w, h)

  return (
    <div ref={root} className="relative h-full w-full" role="group" aria-label="Processor orbit: choose a target">
      <AnimatePresence>
        <motion.div key={active} aria-hidden="true" className="pointer-events-none absolute left-1/2 rounded-full"
          style={{ top: cy, width: main * 1.6, height: main * 1.6, x: '-50%', y: '-50%', background: `radial-gradient(closest-side, ${art.rim}38, ${art.rim}12 55%, transparent 75%)` }}
          initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} transition={{ duration: 0.7 }} />
      </AnimatePresence>
      <div aria-hidden="true" className="pointer-events-none absolute left-1/2 rounded-[50%] border border-line-strong/40"
        style={{ top: cy + ringDy, width: rx * 2, height: ry * 2, transform: `translate(-50%, -50%) rotate(-9deg)` }} />
      <div aria-hidden="true" className="pointer-events-none absolute left-1/2 rounded-[50%]"
        style={{ top: cy + main * 0.46, width: main * 0.9, height: main * 0.13, transform: 'translateX(-50%)', background: 'radial-gradient(closest-side, var(--t-shadow-chip), transparent 75%)', zIndex: 5 }} />
      {ids.map((id) => {
        const isActive = id === active
        const a = artFor(id, labels[id])
        return (
          <button key={id} type="button" ref={(el) => { els.current[id] = el }} tabIndex={isActive ? -1 : 0}
            aria-label={isActive ? `${a.name} (selected)` : `Select ${a.name}`} aria-current={isActive ? 'true' : undefined}
            disabled={disabled && !isActive} onClick={() => { if (!isActive && !disabled) onSelect(id) }}
            onPointerEnter={() => !isActive && setHovered(id)} onPointerLeave={() => setHovered(null)}
            onFocus={() => !isActive && setHovered(id)} onBlur={() => setHovered(null)}
            className={`absolute rounded-2xl p-0 will-change-transform focus-visible:outline-offset-4 ${isActive ? 'cursor-default' : 'cursor-pointer'} ${disabled && !isActive ? 'cursor-not-allowed' : ''}`}
            style={{ background: 'none', border: 0 }}>
            <div ref={(el) => { inner.current[id] = el }} className="size-full"><ChipImage art={a} className="size-full" /></div>
          </button>
        )
      })}
      <div ref={tip} role="tooltip" aria-hidden={!hover} className="pointer-events-none absolute left-0 top-0 z-40 whitespace-nowrap rounded-full border border-line-strong bg-glass px-3 py-1 text-xs font-semibold text-ink opacity-0 backdrop-blur-md transition-opacity duration-150">
        {hover ? artFor(hover, labels[hover]).name : ''}
      </div>
    </div>
  )
}
