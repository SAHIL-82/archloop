export interface TargetArt {
  id: string
  name: string
  watermark: string
  /** Rim-light / atmospheric glow hue for this chip. */
  rim: string
  /** Expected image: frontend/public/chips/<id>.png */
  image: string
}

export const TARGET_ART: Record<string, TargetArt> = {
  apple_silicon: { id: 'apple_silicon', name: 'Apple Silicon', watermark: 'ARM64 NEON', rim: '#9DB8FF', image: '/chips/apple_silicon.png' },
  intel_x86: { id: 'intel_x86', name: 'Intel/AMD x86-64', watermark: 'X86-64 AVX2', rim: '#5BC0FF', image: '/chips/intel_x86.png' },
  snapdragon_arm: { id: 'snapdragon_arm', name: 'Snapdragon X', watermark: 'SNAPDRAGON', rim: '#FF8A4C', image: '/chips/snapdragon_arm.png' },
  mobile_arm64: { id: 'mobile_arm64', name: 'Mobile ARM64', watermark: 'MOBILE ARM64', rim: '#C58BFF', image: '/chips/mobile_arm64.png' },
}

export const TARGET_ORDER = ['apple_silicon', 'intel_x86', 'snapdragon_arm', 'mobile_arm64']

export function artFor(id: string, label?: string): TargetArt {
  return TARGET_ART[id] ?? { id, name: label ?? id, watermark: (label ?? id).toUpperCase(), rim: '#9DB8FF', image: `/chips/${id}.png` }
}
