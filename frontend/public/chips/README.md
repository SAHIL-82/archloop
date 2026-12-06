# Processor imagery (`/chips/<target_id>.png`)

The hero orbit stage and the processor dock load exactly these filenames. Swap in other studio PNGs at any time
(transparent background; any aspect ratio, it is contained in a square; 800-1200 px is plenty). No code change needed.

| File | Target | Source |
|---|---|---|
| `apple_silicon.png` | Apple Silicon (Mac) | user-supplied render ("M-SERIES" die), black background cut out |
| `intel_x86.png` | Intel/AMD x86-64 | user-supplied Intel Core render, baked checkerboard cut out |
| `snapdragon_arm.png` | Snapdragon X | user-supplied Snapdragon X Elite render, baked checkerboard cut out |
| `mobile_arm64.png` | Mobile ARM64 | user-supplied MediaTek Dimensity / Snapdragon Gen 5 render, baked checkerboard cut out |

Originals came from `~/Downloads/Gemini_Generated_Image_*.png` (opaque PNGs with the background baked in; the cutouts here are real alpha).
If a file is missing or fails to load, the UI shows a metallic plate with the target name (never a broken-image icon).
