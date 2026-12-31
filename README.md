# ArchLoop

[![CI](https://github.com/SAHIL-82/archloop/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/SAHIL-82/archloop/actions/workflows/ci.yml)

**Closed-loop, verifiable C++ numerical kernel optimization powered by Clang diagnostics, Agnes 3.0 Flash, differential verification, Google Benchmark, `llvm-mca`, and a CPU microarchitecture simulator.**

Compilers routinely emit missed-vectorization remarks on branchy Array-of-Structures (AoS) loops, while raw LLM code rewrites can silently introduce off-by-one bugs, semantic drift, or performance regressions. ArchLoop closes that loop: it extracts real compiler diagnostics, uses Agnes 3.0 Flash to propose portable C++17 rewrites, independently checks candidate outputs with bit-exact differential tests and real hardware benchmarks, and requires human approval before the final full-dataset run.

---

## Architecture

ArchLoop separates deterministic C++ execution from AI orchestration, static prediction, and human review:

| Layer | Directory | Tech Stack | Responsibility |
| :--- | :--- | :--- | :--- |
| **Execution Engine** | `/engine` | C++17, Clang (`-O3 -march=native -Rpass*`), CMake, Google Benchmark | Compiles `baseline_kernel.hpp`, `candidate_kernel.hpp`, and `negative_control.hpp`; runs deterministic dataset generation (`dataset_gen`), 8-case differential testing (`verifier`), real timing (`bench_runner`), and full-dataset execution (`executor`). |
| **Orchestration Backend** | `/backend` | Python, FastAPI, Agnes 3.0 Flash, `llvm-mca` | Probes host hardware (`hw_probe.py`), captures Clang vectorization remarks (`clang_runner.py`), runs bounded 3-attempt Agnes synthesis with HTTP 429 backoff (`agnes_client.py`), enforces static safety checks and concurrency locks (`orchestrator.py`), analyzes emitted `.s` assembly (`asm_metrics.py`, `custom_cpp.py`), and logs runtime failures (`failure_logger.py`). |
| **Silicon Simulator** | `/simulators` | Python, Clang assembly output | Predicts steady-state loop timing for Apple Silicon, Intel/AMD x86-64, and Snapdragon X Elite cores. Served by the backend under `/api/simulator`. |
| **Workbench UI** | `/frontend` | React, TypeScript, Tailwind CSS, Vite | Provides Showcase, Workbench, Benchmarks, and Failure Log views; displays side-by-side code diffs, before/after Clang remarks, static assembly metrics, `M records/s` benchmark tables, the Human Review Gate, and the **Test Run on Silicon Sim** panel. |

**Kernel contract:** Agnes may modify only `engine/include/candidate_kernel.hpp`. The baseline, negative control, telemetry types, and harness are read-only to it. The committed candidate is a baseline-equivalent stub, so every run starts from scratch.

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

## Silicon Simulator

After a run, **Test Run on Silicon Sim** compares the original and rewritten kernels on a chosen processor profile. It compiles to assembly and analyses it; the submitted code is never executed. See [`simulators/README.md`](simulators/README.md) for the model and its limits.

| Family | Profiles | Status |
| :--- | :--- | :--- |
| **Apple Silicon** | M1 Firestorm, M3 Everest, M4 Everest | A profile matching your Mac can be calibrated; the committed report is for M3 |
| **Intel / AMD x86-64** | Skylake, Raptor Cove, Zen 4, Zen 5 | Uncalibrated model estimate |
| **Snapdragon X Elite** | Oryon (X1E-80-100) | Unvalidated model estimate |

* **Calibration (Apple M3, hardware counters, 15 kernels):** mean absolute error **23.9%** across all kernels and **25.6%** on L1 compute kernels, with the faster/slower direction correct on **4/4** kernel pairs. Predicted speedups can be far off in size (`gemm`: predicted 32×, measured 12.8×), so read them as directional.
* **Not modelled:** multiple cores, branch mispredicts on Apple and x86 profiles, thermals, and overlap between outer-loop iterations.
* **Toolchain limits:** Apple profiles need the macOS C++ headers, so on Linux they fail to compile. The Zen 5 and Snapdragon profiles need a Clang that knows `znver5` and `oryon-1` (Clang 18 does not).

```bash
sudo python3 -m simulators.calibration.run_calibration              # PMU counters (macOS)
python3 -m simulators.calibration.run_calibration --mode=wallclock  # no root
```

---

## Where Agnes 3.0 Flash Is Used

* **Bottleneck Diagnosis & Strategy:** Receives Clang `-Rpass-missed` / `-Rpass-analysis` remarks, target hardware profile details, optimization purpose (`Max Throughput`, `Low Memory / No-Copy`, `Power / Single-Core`), and optional user constraints.
* **Constrained Code Synthesis:** Generates structured JSON containing a concise technical diagnosis, strategy, hardware levers, assumptions, limitations, and portable C++17 code (raw SIMD intrinsics and unsafe system/I/O calls are rejected prior to compilation).
* **Bounded Retry Loop:** Up to **3 attempts** per run, feeding compiler errors, `verifier` mismatches, or speed-gate rejections back into the next attempt, with exponential backoff on HTTP 429 rate limits (testable live via the UI's **Simulate HTTP 429** toggle).
* **Model Fallback:** Uses `agnes-3.0-flash`, falling back to `agnes-2.5-flash` if the first returns HTTP 404.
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

### 1. Clone, configure `.env`, and build the C++ engine

```bash
git clone https://github.com/SAHIL-82/archloop.git
cd archloop

# Agnes API key (.env is gitignored)
echo "AGNES_API_KEY=your_api_key_here" > .env

# Native C++17 engine and Google Benchmark targets (CMake downloads Benchmark on first run)
cmake -S engine -B engine/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=clang++
cmake --build engine/build -j

# Local 1M-record telemetry dataset (gitignored)
mkdir -p datasets
./engine/build/dataset_gen datasets/telemetry_1m.bin 1000000 42

# Differential verifier (run from the repo root; exit 0 means all 8 cases pass)
./engine/build/verifier
```

If Google Benchmark fails to compile on Linux with `-Werror,-Winvalid-feature-combination`, add `-DBENCHMARK_ENABLE_WERROR=OFF` to the first `cmake` command and build again.

### 2. Start the backend (port 8000)

```bash
python3 -m venv backend/.venv
backend/.venv/bin/pip install -r backend/requirements.txt
cd backend && .venv/bin/uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

### 3. Start the UI (second terminal)

```bash
cd frontend
npm install
npm run dev
```

Open **http://localhost:5173**. Use that exact origin: the backend's CORS policy allows no other.

---

## API

| Endpoint | Purpose |
| :--- | :--- |
| `GET /api/system` | Host probe, targets, purposes, workloads, and kernel sources |
| `POST /api/baseline` | Clang remarks and, in Mode 1, baseline timing |
| `POST /api/optimize` | Bounded Agnes optimization run |
| `POST /api/custom_cpp` | Static analysis of a custom snippet |
| `POST /api/execute` | Full-dataset run after approval |
| `POST /api/reject` | Restore the stub candidate and rebuild |
| `GET /api/history` | Run history |
| `GET /api/failures` | Failure log (`limit`, `format=download`) |
| `GET /api/simulator/profiles` | Simulator processor profiles |
| `POST /api/simulator/run` | Pipeline view of one kernel |
| `POST /api/simulator/compare` | Before/after prediction for two kernels |

Run history and failures are written to `benchmarks/history.json` and `benchmarks/failures.jsonl` (both gitignored).

---

## Tests

```bash
cd backend && .venv/bin/pytest -q   # one live Agnes call; skipped without an API key
```

```bash
pip install -r simulators/requirements.txt
python3 -m pytest simulators/tests -q   # from the repo root
```

```bash
cd frontend && npm run build && npm run lint
```

Parts of both Python suites depend on the host toolchain (see **Toolchain limits** above), so expect failures on Linux with Clang 18.

---

## Security Notes

* Never commit `.env` or print `AGNES_API_KEY`.
* The custom C++ validator and the simulator screening are blocklist/allowlist checks, **not a sandbox**. Run ArchLoop on a trusted machine, or inside a container or microVM, and do not expose the backend to a network.
* Mode 1 compiles and runs model-generated code on your machine after static safety checks.
