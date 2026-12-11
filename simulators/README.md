# simulators

Profile-driven CPU microarchitecture simulator for Apple M1/M3/M4 P-cores, Intel and AMD x86-64
cores, and the Qualcomm Oryon core of the Snapdragon X Elite. It predicts steady-state loop timing,
in core and through the memory hierarchy. Predictions are not timings: only an Apple profile that
matches your Mac can be calibrated (below); every other figure is a model estimate.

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
- `x86/` — Intel and AMD profiles, parser and engine
- `oryon/` — Snapdragon X Elite profile and engine (below)

## Comparing two kernels
```python
from simulators.engine.compare import compare
result = compare(original_cpp, optimized_cpp, "apple-m4")
result["verification_card"]
```
Speedup is per element, so each loop's elements per iteration must be known. It is read from
Clang's vectorizer remarks (matched to the hot loop by source line), the loop counter or, for SIMD,
the lanes the addresses prove. Only the hottest loop of each kernel is timed; with several
transformed loops a `MULTIPLE_LOOPS` approximation says so. A scalar loop whose count cannot be proved
is timed per iteration (`PER_ITERATION_ESTIMATE`, confidence capped at Medium). SIMD with unprovable
lanes still raises `WorkUnknown`: pass `work_per_iter=(original, optimized)`.
Results carry an `approximations` list for everything the model assumed.

## Memory hierarchy
```python
compare(original, optimized, "apple-m4", working_set_bytes=64 << 20)   # runs nothing
compare(original, optimized, "apple-m4", address_source="native", driver=driver_cpp)
```
- **Symbolic** addresses are inferred from the hot loop. A nested loop is traced as its innermost
  loop (`NESTED_LOOP`: outer-loop order is approximated). Strides computed without loaded data
  (`AddressUnderivable`) fall back to all-in-L1 timing (`memory_model_skipped`). Pointer chasing
  raises `TraceUnknown`.
- **Native** compiles both kernels with load/store instrumentation and **runs them on this Mac**
  under `sandbox-exec` (no network, no fork, writes only to its temp dir, no reads under
  `/Users`). The sandbox is a guard rail, not a security boundary for hostile code: screen
  model-generated source first. `driver` declares the kernel and defines `void archloop_run()`.
  `memset`/`memcpy` calls inside the kernel are not traced.
- L2/SLC bandwidth and the page-walk cost are estimates; `L2_BOUND` results depend on them.
- The simulator can run up to ~16% faster than the analytical L2 bandwidth bound on some loops.
  `compare` takes speedups from the analytical layer.

## Hardware calibration
```bash
sudo python3 -m simulators.calibration.run_calibration                  # PMU counters
python3 -m simulators.calibration.run_calibration --mode=wallclock      # no root
python3 -m simulators.calibration.run_calibration --repredict           # re-score saved measurements
```
Compiles and runs the 15 kernels in `calibration/kernels.py` on this Mac, prints a table and
writes `calibration/calibration_report.json`. `compare` then quotes that report's error figures
for the matching profile (`ARCHLOOP_CALIBRATION_REPORT` overrides the path) and sets its speedup
range to +/- the mean error (+/-25% for uncalibrated profiles). ArchLoop serves the same
predictions at `/api/simulator` and in its "Test Run on Silicon Sim" panel.

- Wall-clock mode converts time to cycles with a dependent-add chain timed around every run.
  DRAM-bound kernels still vary by about 10% between runs.
- kpc mode loads Apple's private `kperf`/`kperfdata` frameworks; a macOS update can break it.
  It falls back to wall-clock and says why.
- Only the profile matching this Mac is calibrated. The other profiles stay unverified.
- The L2 figure is what one kernel achieved, so it only bounds the link from below.

## Not modelled
Overlap between iterations of an outer loop (only the innermost loop is timed, which can
overstate a short reduction loop's cost by 2x), multiple cores (coherence, shared bandwidth), hardware write-streaming (every store miss reads the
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

## Qualcomm Oryon (Snapdragon X Elite), unvalidated model estimate
`snapdragon-x-elite` (also `oryon_x1e_80_100`, `oryon-1`). `engine.compare`, `simulate_kernel` and
`/api/simulator` hand it to `oryon/runner.py`, never to the Apple engine; `engine.predict` refuses it
because there is no calibration. It cross-compiles freestanding for `aarch64-linux-gnu` with
`-mcpu=oryon-1+fp16`. Nothing has been validated against hardware.

```bash
python3 -m simulators.oryon.scripts.validation_sweep    # kernels, regimes and badges across chips
python3 -m simulators.oryon.scripts.mca_side_by_side    # microkernels against llvm-mca
```

**What is modelled**
- Front end: `decode.py` (macro-fusion, rename elimination), `branch.py` (BTB, TAGE, indirect, return
  stack), `ifu.py` (fetch windows, L1I, ITLB).
- Back end (`backend.py`): 16 ports, per-pipe reservation stations, 680-entry ROB, 192/56 load/store
  queues, structure-access cracking. Timings are LLVM's, with every departure in
  `data/sched/overrides.json` tagged `quirk`, `spec` or `estimate` (`schedule.py`).
- Memory (`memory.py`, `traces.py`): L1D with conflict misses, inclusive L2, victim SLC, DRAM, TLBs,
  store forwarding. Addresses are synthesized or supplied; array placement is the `layout` argument.
  Time comes from the cycle simulation (768 iterations, second half timed); bounds, traffic and badges
  come from that same run. Events are traced for the first 96 iterations.
- Regimes (`regimes.py`) and diagnostics (`diagnostics.py`, `roofline.py`): hazard badges, structure
  peaks, error-budget band and calibration disclosure, returned in the `oryon` block.

**Request settings (Snapdragon only):** `clock_mode` (`boost_1c`, `all_core_peak`,
`sustained_ultrabook`), `abi` (`classic_arm64`, `arm64ec`), `large_pages`, `layout` (`staggered`,
`aligned_16k`). Without `clock_mode`, `mode` selects boost or sustained. The speedup range uses the
upper edge of the active error band; the bands are estimates, not measurements.

**Limitations**
- The cost of 16 KB conflict misses depends on the order accesses reach L1 and on the replacement
  policy; the real policy is unknown (true LRU is assumed).
- Nested loops are not traced, so tiled kernels cannot be timed with a working set.
- One core only: no coherence timing, shared-cache contention or shared bandwidth.
- ARM64EC indirect-call checks are reported, not timed; a hot loop with a call is refused.
- The `0x8154` correlation/replay prefetcher is not modelled; `WriteAtomic` timing is an estimate.
- LLVM's model has gaps (`llvm-mca` rejects `ldr x`, `fcvtzs.4s`, `nop`) and costs a plain `add` as a
  shifted one; see the profile's `isa.llvm_quirks`.
- Large working sets are slow to simulate: tens of seconds per kernel at 64 MiB.

**Schedule data:** `data/llvm/` holds LLVM's `AArch64SchedOryon.td` (tag and hash in `SOURCE.json`).
`python3 -I simulators/oryon/scripts/extract_oryon_sched.py --td
simulators/oryon/data/llvm/AArch64SchedOryon.td --out simulators/oryon/data/sched` regenerates
`data/sched/oryon_1.json`.

## Adding a CPU family
Add a profile JSON. A new ISA also needs its own parser under `frontend/`, and
`compiler_driver.check_flags` / `BASE_FLAGS` review.
