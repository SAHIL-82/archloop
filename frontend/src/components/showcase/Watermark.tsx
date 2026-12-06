import { AnimatePresence, motion } from 'motion/react'

export function Watermark({ text }: { text: string }) {
  return (
    <div aria-hidden="true" className="pointer-events-none absolute inset-0 flex items-center justify-center overflow-hidden select-none">
      <AnimatePresence mode="popLayout">
        <motion.div key={text} className="whitespace-nowrap font-black uppercase leading-none tracking-[-0.06em]"
          style={{ fontSize: 'clamp(90px, 15.5vw, 260px)', color: 'var(--t-watermark)' }}
          initial={{ opacity: 0, scale: 1.06, filter: 'blur(12px)' }} animate={{ opacity: 1, scale: 1, filter: 'blur(0px)' }}
          exit={{ opacity: 0, scale: 0.96, filter: 'blur(12px)' }} transition={{ duration: 0.55, ease: [0.22, 1, 0.36, 1] }}>
          {text}
        </motion.div>
      </AnimatePresence>
    </div>
  )
}
