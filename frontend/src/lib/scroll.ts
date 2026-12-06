const reduced = () => window.matchMedia('(prefers-reduced-motion: reduce)').matches

/** Smooth-scroll to a section id (instant under prefers-reduced-motion). Returns false if the id is absent. */
export function scrollToId(id: string, focusId?: string): boolean {
  const el = document.getElementById(id)
  if (!el) return false
  el.scrollIntoView({ behavior: reduced() ? 'auto' : 'smooth', block: 'start' })
  if (focusId) window.setTimeout(() => document.getElementById(focusId)?.focus({ preventScroll: true }), reduced() ? 0 : 600)
  return true
}
