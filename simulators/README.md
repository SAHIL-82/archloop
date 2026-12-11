# simulators

Profile-driven CPU microarchitecture simulator for Apple M1/M3/M4 P-cores. It predicts
steady-state loop timing, in core and through the memory hierarchy. Predictions are not timings:
accuracy is whatever the calibration below measures on your Mac.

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

## Qualcomm Oryon (model estimate, unvalidated)
`snapdragon-x-elite` (also `oryon_x1e_80_100`, `oryon-1`) is listed and selectable. `engine.compare`,
`simulate_kernel` and `/api/simulator` hand it to `oryon/runner.py`, never to the Apple engine;
`engine.predict` refuses it because there is no calibration. Cycles come from the Oryon cycle simulator.
It cross-compiles freestanding for `aarch64-linux-gnu` with `-mcpu=oryon-1+fp16`.

- Request settings (Snapdragon only): `clock_mode` (`boost_1c`, `all_core_peak`,
  `sustained_ultrabook`), `abi` (`classic_arm64`, `arm64ec`), `large_pages`, `layout`
  (`staggered`, `aligned_16k`). Without `clock_mode`, `mode` selects boost or sustained.
- Results add an `oryon` block: hazard badges (`diagnostics.py`), structure peaks, the error-budget
  regime and the calibration disclosure. The speedup range uses the upper edge of that regime's band.
  The bands are estimates, not measurements.
- A 64 MiB working set takes tens of seconds per kernel: the cache replay is not optimized.

- Phase 2: `oryon/decode.py` (macro-fusion, rename elimination), `branch.py` (BTB, TAGE, indirect,
  return stack), `ifu.py` (fetch windows, L1I, ITLB) and `reu.py`, which drives the shared
  out-of-order core through them: `reu.simulate_loop(hot_loop(decode.parse(asm, profile)), profile)`.
  The predictor hash functions, tag widths and indirect predictor layout are this model's own
  estimates.
- Phase 3: `oryon/backend.py` gives `ooo_sim` the 16-port back end (per-pipe reservation stations,
  192/56 load/store queues, store-data and cross-domain ports, structure-access cracking).
  `oryon/schedule.py` names each instruction's LLVM opcode and applies `data/sched/overrides.json`,
  where every departure from LLVM is tagged `quirk`, `spec` or `estimate`. Data accesses are ideal L1
  hits, so `reu.simulate_loop` is a core study, not a prediction.
- `python3 -m simulators.oryon.scripts.mca_side_by_side` compares microkernels with `llvm-mca`.
- Phase 4: `oryon/memory.py` (L1D with conflict-miss detection, inclusive L2, victim SLC, DRAM, TLBs,
  store forwarding), `traces.py`, `roofline.py` and `regimes.py` (clock modes, ARM64EC, coherence
  warnings). `oryon.engine.evaluate(source, working_set_bytes=...)` studies one kernel end to end. Addresses are synthesized or supplied; array placement is the `layout` argument. Nothing is
  validated against hardware.
- `oryon/data/llvm/` holds LLVM's `AArch64SchedOryon.td` (tag and hash in `SOURCE.json`).
- `python3 -I simulators/oryon/scripts/extract_oryon_sched.py --td simulators/oryon/data/llvm/AArch64SchedOryon.td --out simulators/oryon/data/sched`
  regenerates `data/sched/oryon_1.json`.
- LLVM's model has gaps (`llvm-mca` rejects `ldr x`, `fcvtzs.4s`, `nop`) and costs a plain `add`
  as a shifted one; see the profile's `isa.llvm_quirks`.

## Adding a CPU family
Add a profile JSON. A new ISA also needs its own parser under `frontend/`, and
`compiler_driver.check_flags` / `BASE_FLAGS` review.
