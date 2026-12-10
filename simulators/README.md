# simulators

Profile-driven CPU microarchitecture simulator for Apple M1/M3/M4 P-cores. It predicts
steady-state loop timing, in core and through the memory hierarchy. **Nothing is measured on
hardware.**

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
- `profiles/` — one JSON per core, plus the validating registry. `llvm_cyclone_baseline`
  models stock LLVM for comparison; it is not hardware.
- `frontend/` — compiler driver and AArch64 parser
- `engine/` — `analytical` (lower bound), `ooo_sim` (cycle level), `compare`, `spu_adapter`

## Comparing two kernels
```python
from simulators.engine.compare import compare
result = compare(original_cpp, optimized_cpp, "apple-m4")
result["verification_card"]
```
Speedup is per element, so each loop's elements per iteration must be known. It is read from
Clang's vectorizer remarks or the loop counter; hand-written SIMD raises `WorkUnknown`, and you
pass `work_per_iter=(original, optimized)`. Only the hottest loop of each kernel is timed.

## Memory hierarchy
```python
compare(original, optimized, "apple-m4", working_set_bytes=64 << 20)   # runs nothing
compare(original, optimized, "apple-m4", address_source="native", driver=driver_cpp)
```
- **Symbolic** addresses are inferred from the hot loop. Nested loops (tiling), and strides that
  cannot be derived, raise `TraceUnknown`.
- **Native** compiles both kernels with load/store instrumentation and **runs them on this Mac**
  under `sandbox-exec` (no network, no fork, writes only to its temp dir, no reads under
  `/Users`). The sandbox is a guard rail, not a security boundary for hostile code: screen
  model-generated source first. `driver` declares the kernel and defines `void archloop_run()`.
  `memset`/`memcpy` calls inside the kernel are not traced.
- L2/SLC bandwidth and the page-walk cost are estimates; `L2_BOUND` results depend on them.
- The simulator can run up to ~16% faster than the analytical L2 bandwidth bound on some loops.
  `compare` takes speedups from the analytical layer.

## Not modelled
Multiple cores (coherence, shared bandwidth), hardware write-streaming (every store miss reads the
line first), branch mispredicts, scheduler queue sizes, thermals and clock changes. Overlap of
cache misses is limited only by the load queue, which is optimistic for random access. Loops with
function calls are refused; loops with internal branches count every path.

## Profile conventions
- `null` means unknown; the engine treats a null capacity as unlimited and lists it in `unmodeled`.
- `provenance` (JSON pointer -> tag) and `instruction_classes.*.source` say where numbers came from.
- Port ids on M3/M4 differ from M1 (LSU `u9-u12`, FP `u13-u16`). Select ports by capability.

## Trace compatibility with cell-spu-sim
`engine/spu_adapter` writes `spu-trace` v1 files the viewer loads. Port p appears as SPE `p//2`,
pipe `p%2`, so "SPE 5" means ports u11/u12 of one core. Stall causes are mapped onto the viewer's
SPU wording (the real cause is in `cause`), and instruction text is in `asm`, not disassembled.

## Adding a CPU family
Add a profile JSON. A new ISA also needs its own parser under `frontend/`, and
`compiler_driver.check_flags` / `BASE_FLAGS` review.
