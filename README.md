# ArchLoop

**Closed-loop, verifiable C++ numerical kernel optimization powered by Clang diagnostics, Agnes 3.0 Flash, differential verification, Google Benchmark, and `llvm-mca`.**

Compilers routinely emit missed-vectorization remarks on branchy Array-of-Structures (AoS) loops, while raw LLM code rewrites can silently introduce off-by-one bugs, semantic drift, or performance regressions. ArchLoop closes that loop: it extracts real compiler diagnostics, uses Agnes 3.0 Flash to propose portable C++17 rewrites, independently checks candidate outputs with bit-exact differential tests and real hardware benchmarks, and requires human approval before the final full-dataset run.

---

## Architecture

ArchLoop is organized as a three-layer stack separating deterministic C++ execution from AI orchestration and human review:

| Layer | Directory | Tech Stack | Responsibility |
| :--- | :--- | :--- | :--- |
| **Execution Engine** | `/engine` | C++17, Clang (`-O3 -march=native -Rpass*`), CMake, Google Benchmark | Compiles `baseline_kernel.hpp`, `candidate_kernel.hpp`, and `negative_control.hpp`; runs deterministic dataset generation (`dataset_gen`), 8-case differential testing (`verifier`), real timing (`bench_runner`), and full-dataset execution (`executor`). |
| **Orchestration Backend** | `/backend` | Python, FastAPI, Agnes 3.0 Flash, `llvm-mca` | Probes host hardware (`hw_probe.py`), captures Clang vectorization remarks (`clang_runner.py`), runs bounded 3-attempt Agnes synthesis with HTTP 429 backoff (`agnes_client.py`), enforces static safety checks and concurrency locks (`orchestrator.py`), analyzes emitted `.s` assembly (`asm_metrics.py`, `custom_cpp.py`), and logs runtime failures (`failure_logger.py`). |
| **Workbench UI** | `/frontend` | React, TypeScript, Tailwind CSS, Vite | Provides Showcase, Workbench, Benchmarks, and Failure Log views; displays side-by-side code diffs, before/after Clang remarks, static assembly metrics, `M records/s` benchmark tables, and the Human Review Gate. |

---

## Operating Modes

1. **Mode 1 — Native Verified + Live Benchmarks (Host-Matched Target)**
   * Automatically enabled when the selected target architecture matches the host CPU (e.g., Apple Silicon ARM64 on M-series Macs, or Intel/AMD x86-64 on Linux/WSL2).
   * Compiles Agnes's rewritten `candidate_kernel.hpp` cleanly (explicitly removing prior target `.o` files and binaries to prevent macOS `make 3.81` timestamp staleness).
   * Runs **8/8 bit-exact differential checks** against the reference AoS baseline (covering edge lengths, integer overflow, non-`1` truthy masks where `valid != 0`, and full-dataset equivalence).
   * Enforces a Google Benchmark speed gate requiring at least a **1.10× one-shot speedup** (`candidate_oneshot <= 0.90 × baseline_aos`, including AoS→SoA conversion overhead) and `candidate_kernel <= baseline_aos`.
   * Pauses at the **Human Review Gate** (`Approve & Run Full Dataset`, `Revise with Constraint`, `Reject & Keep Baseline`, and post-approval `Reset to Stub`).

2. **Mode 2 — Cross-Target Static Remarks (Live Timing Disabled)**
   * Automatically enabled when targeting a processor architecture different from the host (e.g., targeting Intel/AMD x86-64, Snapdragon X, or Mobile ARM64 from an Apple Silicon Mac).
   * Runs static Clang diagnostics and Agnes rewrites without fabricating or estimating native runtime timings.

3. **Custom C++ Snippet — Static Analysis Only (No Execution)**
   * Accepts user-provided pure C++ compute functions up to **8 KB** using an explicit header allowlist (`<algorithm>`, `<array>`, `<cmath>`, `<cstddef>`, `<cstdint>`, `<cstring>`, `<limits>`, `<numeric>`, `<type_traits>`, `<vector>`).
   * Compiles strictly to assembly (`clang++ -std=c++17 -O3 -S`, 15 s timeout)—**never links or executes the binary**.
   * Extracts Clang vectorization width/interleave factors, hot-loop conditional branches vs. SIMD ops, and (when `llvm-mca` is installed) simulated **Block RThroughput** and **IPC**.
   * Flags suspected semantic drift via `-Wunused-parameter` checks and negation-aware diagnostic scanning, displaying an amber **Static Vectorization Only — Correctness Not Runtime-Tested (Execution Disabled for Safety)** banner.

4. **Sequential Negative Control**
   * Evaluates a loop-carried dependency (`negative_control.hpp`) that cannot be safely auto-vectorized. ArchLoop detects the Clang diagnostic, retains the baseline, and skips calling Agnes rather than fabricating an optimization.

---

## Where Agnes 3.0 Flash Is Used

* **Bottleneck Diagnosis & Strategy:** Receives Clang `-Rpass-missed` / `-Rpass-analysis` remarks, target hardware profile details, optimization purpose (`Max Throughput`, `Low Memory / No-Copy`, `Power / Single-Core`), and optional user constraints.
* **Constrained Code Synthesis:** Generates structured JSON containing a concise technical diagnosis, strategy, hardware levers, assumptions, limitations, and portable C++17 code (raw SIMD intrinsics and unsafe system/I/O calls are rejected prior to compilation).
* **Bounded Retry Loop:** Up to **3 attempts** per run, feeding compiler errors, `verifier` mismatches, or speed-gate rejections back into the next attempt, with exponential backoff on HTTP 429 rate limits (testable live via the UI's **Simulate HTTP 429** toggle).
* **Full Traceability:** Every run surfaces attempt counts, token usage, estimated API cost (typically under `$0.001` per run in testing), and raw failure details.

---

## Reproducible Evidence

### Mode 1: Native Apple Silicon (`Telemetry 1M`, Google Benchmark Medians)

Exact speedups vary across live Agnes generations; representative verified runs on Apple Silicon (ARM64 NEON) achieved **2.39×–2.5× end-to-end** (including AoS→SoA conversion) and **2.52×–4.9× kernel-only**:

| Variant | Median Time (Sample Run) | Speedup vs. Baseline | Verifier |
| :--- | :--- | :--- | :--- |
| **Baseline AoS** | `1.51 ms` | `1.00×` | Reference |
| **One-Shot (incl. AoS→SoA conversion)** | `0.63 ms` | `2.39×` | `8/8` exact match |
| **Kernel-Only (SoA pre-converted)** | `0.60 ms` | `2.52×` | `8/8` exact match |

*Note: The UI displays consistent logical throughput in **`M records/s`** across all three rows so differing byte footprints between AoS (24 B/record) and SoA (8 B/record) do not produce misleading negative deltas.*

### Custom C++ Static Mode (`sum_above` Sample, Apple Silicon ARM64 + `llvm-mca`)

| Static Metric | Before (Scalar) | After (Agnes Rewrite) |
| :--- | :--- | :--- |
| **Elements / Iteration (Clang Remark)** | `1` *(8× unrolled in asm)* | `8` *(width 2 × interleave 4)* |
| **Conditional Branches (Hot Loop / Function)** | `9 / 15` | `1 / 5` |
| **SIMD Vector Ops (Hot Loop / Function)** | `0 / 0` | `36 / 54` |
| **`llvm-mca` Block RThroughput (cycles)** | `17.0` | `13.3` |
| **`llvm-mca` Simulated IPC** | `2.53` | `3.08` |

*Static assembly and `llvm-mca` figures are simulated estimates assuming L1 cache hits and an idealized out-of-order pipeline; they do not replace Mode 1 runtime benchmarks.*

---

## Quick Start

### Prerequisites

* **OS:** macOS (Apple Silicon or Intel) or Linux / Windows **WSL2 (Ubuntu)** for native Mode 1 builds. *(Native Windows PowerShell/MSVC is not currently supported.)*
* **Toolchains:** `clang++` (C++17), `cmake`, `make`, Python 3.10+, Node.js 18+, and an Agnes API key.
* **Optional (`llvm-mca`):** On macOS, install Homebrew LLVM (`brew install llvm`) for static pipeline simulation (`/opt/homebrew/opt/llvm/bin/llvm-mca`). On Ubuntu/WSL2, install `llvm`.

### 1. Clone, Configure `.env`, and Build the C++ Engine

```bash
git clone [https://github.com/SAHIL-82/archloop.git](https://github.com/SAHIL-82/archloop.git)
cd archloop

# Configure your Agnes API key (gitignored)
echo "AGNES_API_KEY=your_api_key_here" > .env

# Build the native C++17 engine and Google Benchmark targets
cmake -S engine -B engine/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=clang++
cmake --build engine/build -j

# Generate the local 1M telemetry dataset (gitignored)
./engine/build/dataset_gen datasets/telemetry_1m.bin 1000000 42
