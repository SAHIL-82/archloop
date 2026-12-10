# simulators

Profile-driven CPU microarchitecture simulator. Phase 1 is the foundation layer for
Apple M1/M3/M4 P-cores. **There is no timing engine yet.**

```python
from simulators.profiles.loader import get_profile, list_profiles
from simulators.frontend.compiler_driver import compile_kernel
from simulators.frontend.aarch64_parser import parse_asm, hot_loop

profile = get_profile("apple-m4")            # or "apple_m4_everest"
result = compile_kernel(cpp_source, profile)  # clang++ -O3 -ffast-math -S -mcpu=apple-m4
loop = hot_loop(parse_asm(result.asm, profile))
```

```
pip install -r simulators/requirements.txt
python3 -m pytest simulators/tests -q        # from the repo root
```

## Layout
- `schemas/` — CPU profile and simulation trace contracts
- `profiles/` — one JSON per core, plus the validating registry
- `frontend/` — compiler driver and AArch64 parser

## Profile conventions
- `null` means unknown. The engine must not invent a default silently.
- `instruction_classes.*.source`: `spec`, `derived` (inferred from port counts) or `estimate`.
- Port ids on M3/M4 differ from M1 (LSU `u9-u12`, FP `u13-u16`). Select ports by capability.
- Not yet filled: `mispredict_penalty_cycles`, `stlf_rules`, several M3 ROB/PRF sizes.

## Trace compatibility with cell-spu-sim
The event shape (`c, comp, kind, seq, pc, flags`, `issue/stage_enter/stall/bypass/flush/insn_execute`)
and the report rows follow `spu-trace` v1, but its viewer cannot load these traces directly.
An adapter must rewrite `header`, map `core` to `spe` and `insn` text to a word, and the viewer
only distinguishes two pipes (even/odd) where these cores have 14-16 ports.

## Adding a CPU family
Add a profile JSON. A new ISA also needs its own parser under `frontend/`, and
`compiler_driver.check_flags` / `BASE_FLAGS` review.
