import { useEffect, useState } from 'react'

/**
 * Returns the id of the last section (in `ids` order) whose top has passed the upper-middle of the viewport.
 * Elements are looked up on every check, so sections mounted later (e.g. #benchmarks after a run) are tracked.
 */
export function useScrollSpy(ids: string[]): string {
  const [active, setActive] = useState(ids[0])
  const key = ids.join('|')
  useEffect(() => {
    const list = key.split('|')
    const update = () => {
      const line = window.innerHeight * 0.45
      let current = list[0]
      for (const id of list) {
        const el = document.getElementById(id)
        if (el && el.getBoundingClientRect().top <= line) current = id
      }
      setActive(current)
    }
    // Also fires when content mounts or unmounts without any scrolling.
    const ro = new ResizeObserver(update)
    ro.observe(document.body)
    window.addEventListener('scroll', update, { passive: true })
    window.addEventListener('resize', update)
    return () => {
      ro.disconnect()
      window.removeEventListener('scroll', update)
      window.removeEventListener('resize', update)
    }
  }, [key])
  return active
}
