# How ArchLoop works

This guide follows one kernel from C++ source to a predicted speedup. It assumes you know C++ and what a CPU pipeline is. The figures come from files in this repo, or from arithmetic on them.

## The loop in one picture

```
baseline_kernel.hpp
  -> Clang remarks       what did the compiler not do?
  -> AI rewrite          candidate_kernel.hpp
  -> 8 checks            same answers?
  -> speed gate          really faster?
  -> human approval      run the full dataset
  -> simulator (extra)   what limits each loop?
```

The AI proposes; ordinary code decides. The AI (Agnes) may write only `engine/include/candidate_kernel.hpp`.

## 1. The kernel

Each sensor record ([`telemetry_types.hpp`](../engine/include/telemetry_types.hpp)) is 24 bytes:

```cpp
struct TelemetryRecord {
    std::uint64_t timestamp_ns;
    std::uint32_t sensor_id;
    std::int32_t reading;
    std::uint32_t valid;   // 0 = invalid, nonzero = valid
    std::uint32_t _pad;
};
```

The job: over all records with `valid != 0 && reading > threshold`, find the count, sum and maximum. The reference loop ([`baseline_kernel.hpp`](../engine/include/baseline_kernel.hpp)):

```cpp
for (std::size_t i = 0; i < n; ++i) {
    if (recs[i].valid != 0u && recs[i].reading > threshold) {
        ++r.valid_count;
        r.sum_readings += recs[i].reading;
        if (recs[i].reading > r.max_reading) r.max_reading = recs[i].reading;
    }
}
```

The test data ([`dataset_gen.cpp`](../engine/src/dataset_gen.cpp)) is random: `reading` is uniform from -1,000,000 to 1,000,000, and `valid` is true with probability 0.7. The benchmark uses threshold 0.

## 2. Caches, AoS and SoA

A CPU does not fetch one integer from DRAM. It fetches a whole **cache line** and keeps it in small, fast memories. The [M3 profile](../simulators/profiles/apple_m3_everest.json) lists:

| Level | Size | Line |
| :--- | :--- | :--- |
| L1 data cache | 128 KiB | 64 bytes |
| L2 cache (shared) | 16384 KiB | 128 bytes |
| DRAM | 100 ns away, 100 GB/s | |

Our data is an **array of structures (AoS)**: whole records back to back. A **structure of arrays (SoA)** keeps each field in its own array.

```
AoS: [time id reading valid pad][time id reading valid pad] ...
SoA: [reading reading reading ...]  [valid valid valid ...]
```

The kernel needs only `reading` and `valid`: 8 of every 24 bytes. In AoS a 64-byte line holds 64 / 24, under 3 records. In SoA it holds 64 / 4 = 16 readings. For 1,000,000 records the kernel walks 24,000,000 bytes in AoS but 8,000,000 in SoA. SoA also puts same-type values side by side, which SIMD wants. The price is the time and memory to convert.

Size matters. The same dot product, measured at three sizes ([calibration report](../simulators/calibration/calibration_report.json)):

| Arrays total | Data mostly comes from | Cycles per element |
| :--- | :--- | :--- |
| 32 KiB | L1 | 0.177 |
| 4 MiB | L2 | 0.266 |
| 64 MiB | DRAM | 0.406 |

**Blocking** exploits this. One kernel makes four passes over 32 MiB. Running each pass over the whole array costs 0.404 cycles per element. Running all four passes on a block of 4096 floats before moving on keeps the block in L1 and costs 0.232, which is 1.74x faster.

## 3. Step 1: Clang remarks

Clang can report what its loop vectorizer did. From the repo root:

```bash
echo '#include "baseline_kernel.hpp"
AggregateResult w(const TelemetryRecord* r, std::size_t n, std::int32_t t){return baseline_kernel(r,n,t);}' |
clang++ -std=c++17 -O3 -march=native -Iengine/include -x c++ -c - -o /dev/null \
  -Rpass=loop-vectorize -Rpass-missed=loop-vectorize -Rpass-analysis=loop-vectorize
```

With Apple Clang 21 on Apple Silicon, one line of the output is (other compilers may differ):

```
engine/include/baseline_kernel.hpp:9:5: remark: the cost-model indicates that vectorization is not beneficial [-Rpass-missed=loop-vectorize]
```

Clang *chose* not to vectorize; it did not say it was impossible. Its compiled loop tests `valid` with a conditional branch (`cbz`) and skips invalid records. The CPU must guess each branch before it knows the answer, and `valid` is random, so it often guesses wrong. A wrong guess throws away work; the M3 profile estimates the penalty at 15 cycles.

[`clang_runner.py`](../backend/services/clang_runner.py) turns these lines into `{file, line, kind, message}` for the UI and the AI.

For contrast, the **negative control** ([`negative_control.hpp`](../engine/include/negative_control.hpp)) is `acc = acc * a + in[i]`. Each iteration needs the previous result: a **loop-carried dependency**. ArchLoop sees that Clang did not vectorize it and keeps the baseline without calling the AI.

## 4. SIMD and branchless code

**SIMD** (single instruction, multiple data) applies one operation to several values, called lanes. An Apple Silicon NEON register is 128 bits: 128 / 32 = 4 lanes of `int32`, or 128 / 64 = 2 lanes of `int64`.

```
scalar:  a0+b0, then a1+b1, then a2+b2, then a3+b3
SIMD:    [a0 a1 a2 a3] + [b0 b1 b2 b3]      one instruction
```

All lanes do the same thing, so a per-element `if` is a problem. The fix is to compute for every element and use a 0-or-1 **mask**:

```cpp
if (x > t) sum += x;     // branch
sum += x * (x > t);      // branchless
```

The [README](../README.md) shows this on another sample, `sum_above`. As written it is not vectorized and its hot loop has 9 conditional branches and no SIMD operations. Rewritten branchlessly it has width 2 (lanes), interleave 4 (copies of the vector work side by side), 1 branch and 36 SIMD operations.

## 5. Step 2: the AI rewrite

[`agnes_client.py`](../backend/services/agnes_client.py) sends Agnes 3.0 Flash the target CPU, compiler flags, optimization purpose, your constraint, the baseline remarks and the current candidate file. The rules: portable C++17, no intrinsics, inline assembly or threads, and a complete header back as JSON.

[`orchestrator.py`](../backend/services/orchestrator.py) allows 3 attempts, feeding each failure's error into the next. HTTP 429 and 5xx responses are retried after 1, 2 and 4 seconds. Before compiling, text filters reject process, file, network and print calls ([`safety.py`](../backend/services/safety.py)), intrinsics, and missing entry points. If all attempts fail, the previous file is restored.

The core of the committed [`candidate_kernel.hpp`](../engine/include/candidate_kernel.hpp) (a run of the app can overwrite it):

```cpp
for (std::size_t i = 0; i < n; ++i) {
    std::int32_t valid_mask = static_cast<std::int32_t>(vd[i] != 0);
    std::int32_t thresh_mask = static_cast<std::int32_t>(rd[i] > threshold);
    std::int32_t mask = valid_mask & thresh_mask;

    count += static_cast<std::uint64_t>(mask);
    sum += static_cast<std::int64_t>(rd[i]) * static_cast<std::int64_t>(mask);

    std::int32_t candidate = select_if_mask(rd[i], mask);
    if (candidate > max_val) {
        max_val = candidate;
    }
}
```

`&` avoids the short-circuit branch of `&&`. `select_if_mask` uses bit operations to return the reading, or `INT32_MIN` when the mask is 0. The sum is widened to 64 bits.

The file has two entry points:

* `run_candidate_soa` reads two `int32` arrays (the loop above). Clang reports a **vectorized loop**.
* `run_candidate_oneshot` applies the same masks straight to AoS records. Clang reports only an **interleaved loop**: no SIMD, but several iterations side by side, each with its own running totals.

The one-shot loop can still beat the baseline, mainly because it has no unpredictable branch on the data. To test that, set `valid(0.7)` to `valid(1.0)` in a scratch copy of the dataset generator and time both again.

## 6. Step 3: the 8 checks

[`verifier.cpp`](../engine/src/verifier.cpp) runs the baseline, one-shot and SoA versions on the same input. Count, sum and maximum must match exactly.

| Check | Input | What it catches |
| :--- | :--- | :--- |
| `a_n0` | no records | wrong starting values |
| `b_n1` | one record, threshold below and equal | `>=` written for `>` |
| `c_vector_tails` | 7, 15, 1023 records | leftovers after the last full SIMD group |
| `d_negatives_and_boundaries` | negatives, zero, `INT32_MIN`, `INT32_MAX` | sign and mask errors |
| `e_all_invalid_all_valid` | 1000 records | wrong maximum when nothing passes |
| `f_sum_overflow_64bit` | 1,000,003 records of `INT32_MAX` | a 32-bit sum |
| `h_nonunit_valid` | `valid` = 0, 2, 255, `0x80000000` | assuming `valid` is 0 or 1 |
| `g_dataset_bit_exact` | the dataset, 6 thresholds | errors on realistic data |

Why `h` matters: if `to_soa` copied `valid` unchanged, `valid & (reading > threshold)` would compute 2 & 1 = 0 and silently drop a valid record. The committed `to_soa` stores `valid != 0`.

Passing is evidence, not proof: only these inputs were tried.

## 7. Step 4: the speed gate

Correct is not enough. When the target matches your machine, [`bench_runner.cpp`](../engine/src/bench_runner.cpp) times three things with Google Benchmark, and the backend takes the median of 5 repetitions:

* **Baseline**: the AoS loop.
* **One-shot**: records in, answer out. This is what a caller pays.
* **Kernel-only**: the SoA loop, with the arrays built before timing starts.

To pass, one-shot must be at most 0.90 x baseline (at least 1.10x faster) and kernel-only no slower than baseline. The margin stops timing noise from passing.

[`HANDOFF.md`](../HANDOFF.md) records these for the project's *first* candidate (commit `9b3ee7a`), whose one-shot built SoA arrays and then ran the kernel:

| Version | Median | Speedup |
| :--- | :--- | :--- |
| Baseline | 1.53 ms | 1.00x |
| One-shot | 0.67 ms | 2.27x |
| Kernel-only | 0.24 ms | 6.45x |

No file records timings for the committed candidate, so run `bench_runner` yourself.

For a different target there is no timing at all. After a pass, the UI waits for a person; **Approve** runs both kernels on the full dataset and compares again. This approval gate is in the UI, not the API.

## 8. How a core runs your loop

**Out-of-order execution.** The core takes in instructions in program order, runs each as soon as its inputs are ready, and retires them in order. Instructions in flight are tracked in the reorder buffer (about 680 entries, an estimate in the M3 profile).

**Ports.** Execution units sit behind ports. The M3 profile has 16: 8 integer, 4 load/store and 4 floating-point/SIMD. Loads can use only 3 of them, so at most 3 loads start per cycle.

**Latency and throughput.** Latency is how long until a result is usable. Throughput is how many can start per cycle. The profile's floating-point multiply-add has latency 4, yet 4 can start every cycle.

**Dependency chains.** Two calibration kernels do 8 integer operations per iteration:

```cpp
x += k0; x ^= k1; x += k2;   // chain: each waits for the one before
a += k0; b ^= k1; c += k2;   // independent: can run together
```

They measured 1.00 and 0.167 cycles per operation. The independent version is 5.99x faster with the same amount of work.

**Worked example.** A dot product keeps K vector accumulators of 4 floats. Each pass through the loop is limited by the chain (4 cycles, one multiply-add per accumulator) and by loading data (48 bytes per cycle):

| | K = 4 | K = 8 |
| :--- | :--- | :--- |
| Elements per pass | 16 | 32 |
| Chain limit (cycles) | 4 | 4 |
| Load limit: elements x 2 arrays x 4 bytes / 48 | 2.67 | 5.33 |
| Predicted per element: larger limit / elements | 0.25 | 0.167 |
| Measured per element | 0.216 | 0.177 |

More accumulators help until something else becomes the limit.

## 9. Step 5: the simulator

**Test Run on Silicon Sim** compiles both sources to assembly and analyses that. It never runs them. For Apple profiles:

1. Compile with `-O3 -ffast-math` for the chosen CPU.
2. Find the hot loop and how many elements one pass handles.
3. [`analytical.py`](../simulators/engine/analytical.py) computes a lower bound on cycles per pass: the largest of the longest dependency chain, the load and store limits, the busiest port group, and the dispatch limit. A working-set size adds cache and DRAM limits.
4. [`ooo_sim.py`](../simulators/engine/ooo_sim.py) also steps cycle by cycle (fetch, dispatch, issue, retire) for the pipeline view.
5. Speedup is cycles per element before divided by after, shown as a range (+/-25% for M3).

For our kernel, read the result with care:

* It compares `baseline_kernel` with `run_candidate_soa`. The one-shot function and the conversion are not timed.
* It assumes branches are predicted, so it does not see the baseline's `valid` mispredictions.
* The UI's default working set is 32 KiB. The benchmark walks 24,000,000 bytes.
* Its compiler flags differ from the benchmark's `-O3 -march=native`.

## 10. The 23.9% error

To check the model, 15 small kernels were measured on an Apple M3 with hardware counters. For each:

```
error = (predicted - measured) / measured
```

The mean of the absolute errors (MAPE) is **23.9%**, or 25.6% over only the L1 compute kernels. Some rows, in cycles per element:

| Kernel | Predicted | Measured | Error |
| :--- | :--- | :--- | :--- |
| `scalar_int_chain` | 1.000 | 1.001 | -0.1% |
| `dot_k8_l1` | 0.167 | 0.177 | -5.7% |
| `ptr_chase_l1` | 3.000 | 3.556 | -15.6% |
| `stencil_1d_l1` | 0.250 | 0.386 | -35.3% |
| `four_pass_unblocked_32m` | 0.573 | 0.404 | +41.8% |
| `gemm_naive_l1` | 2.000 | 0.864 | +131.4% |

Negative means the model was optimistic. Read 23.9% carefully:

* It is an average, not a limit. Errors run from 0.1% to 131.4%.
* It is not the error of a speedup. For the four before/after pairs, speedup errors are 18.8% (`scalar_int`), 22.5% (`dot`), 75.1% (`four_pass`) and 150.2% (`gemm`).
* It applies to the M3 profile only. The x86 and Snapdragon profiles are unvalidated.

The model did pick the faster side in 4 of 4 pairs, and ranks kernels well (Kendall tau 0.90). On the L1 kernels, stock LLVM's CPU model has 81.4% error.

## 11. Why gemm is far off

`gemm` multiplies two 96 x 96 matrices ([`kernels.py`](../simulators/calibration/kernels.py)). The naive version keeps a running sum (`s += a * b`). The tiled version keeps 4 x 4 = 16 vector accumulators, doing 64 multiply-adds per pass.

| | Predicted | Measured |
| :--- | :--- | :--- |
| Naive, cycles per element | 2.0 | 0.864 |
| Tiled, cycles per element | 0.0625 | 0.0676 |
| Speedup | 32x | 12.8x |

The tiled side is close. The naive side is wrong.

* The naive 2.0 is a 4-cycle chain shared by 2 running sums: 4 / 2.
* The chip took 0.864 x 2 = 1.73 cycles per pass, so each link of a chain cost at most that, not 4.
* The tiled loop has 16 vector multiply-adds for 4 ports: 4 cycles. That equals the assumed chain latency, so a wrong latency stays hidden.

**Likely cause:** some cores can pass a result into the *add* input of the next multiply-add sooner than the full latency. [`model.py`](../simulators/engine/model.py) supports this (`accumulate_latency`), but the M3 profile sets it only for the integer multiply-add, not the floating-point one. This is an inference from the numbers; no test in the repo isolates it. `dot_k4_l1` beating its 4-cycle chain limit points the same way.

A speedup is a ratio, so one bad side spoils it: 2.0 / 0.0625 = 32. Even the bottom of a +/-25% range, 24x, is far above 12.8x.

## 12. Interview questions

**1. What does ArchLoop do?**
It asks an AI to rewrite a slow C++ loop, then accepts the result only if it passes tests and a benchmark.

**2. Why not trust the AI's code?**
It can be subtly wrong or slower while looking reasonable. Compiling proves neither correctness nor speed.

**3. What is a vectorization remark?**
A compiler diagnostic saying whether a loop was vectorized and sometimes why not. Clang prints them with `-Rpass=loop-vectorize` and its `-missed` and `-analysis` forms.

**4. "Not beneficial" versus "not possible"?**
"Not beneficial" is a cost-model judgement about the code as written. A rewrite can change that judgement.

**5. What is SIMD?**
One instruction operating on several lanes at once. A 128-bit register holds 4 `int32` values.

**6. AoS versus SoA?**
AoS stores whole records together; SoA stores each field in its own array. SoA wins when a loop uses few fields, and it suits SIMD.

**7. When does branchless code help?**
When a branch is unpredictable. A predictable branch is cheap, and branchless code does all the work every time.

**8. Can a loop get faster without SIMD?**
Yes: remove mispredicted branches, split dependency chains, or improve memory access.

**9. Latency versus throughput?**
Latency is the wait for one result. Throughput is how many operations can start per cycle.

**10. What is a loop-carried dependency?**
An iteration needs a value from an earlier one, as in `acc = acc * a + x[i]`. It limits how much can overlap.

**11. Why use several accumulators?**
Each forms its own chain, so the core can work on them in parallel, up to its port or memory limit. For floating point this changes the order of addition, so results can differ slightly.

**12. What is out-of-order execution?**
Running instructions when their inputs are ready rather than in program order, while retiring them in order.

**13. What is an execution port?**
A path that issues operations to certain execution units. Too many operations needing the same ports become the bottleneck.

**14. What is a cache line?**
The block moved between memory and cache. Reading neighbouring data is cheap because it arrives together.

**15. Do the 8 checks prove the rewrite correct?**
No. They are differential tests against the baseline on chosen inputs.

**16. Why test `valid` = 2?**
The rule is "nonzero". Code using bitwise `&` with the raw value would wrongly give 2 & 1 = 0.

**17. One-shot versus kernel-only?**
One-shot is the full cost from records to answer. Kernel-only starts from prebuilt arrays, so it hides conversion cost.

**18. Does the simulator run your code?**
No. It compiles to assembly and estimates cycles from a CPU profile.

**19. What does 23.9% MAPE mean?**
Across 15 kernels on one M3, predictions differed from measurement by 23.9% on average. Individual errors can be far larger.

**20. Why is `gemm` predicted 32x but measured 12.8x?**
The naive loop is limited by a dependency chain, and the model seems to overstate its latency. The tiled loop is predicted well, so the ratio comes out too high.
