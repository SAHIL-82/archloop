# ArchLoop

[![CI](https://github.com/SAHIL-82/archloop/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/SAHIL-82/archloop/actions/workflows/ci.yml)

**Closed-loop, verifiable C++ numerical kernel optimization powered by Clang diagnostics, Agnes 3.0 Flash, differential verification, Google Benchmark, `llvm-mca`, and a CPU microarchitecture simulator.**

Compilers routinely emit missed-vectorization remarks on branchy Array-of-Structures (AoS) loops, while raw LLM code rewrites can silently introduce off-by-one bugs, semantic drift, or performance regressions. ArchLoop closes that loop: it extracts real compiler diagnostics, uses Agnes 3.0 Flash to propose portable C++17 rewrites, independently checks candidate outputs with bit-exact differential tests and real hardware benchmarks, and holds the final full-dataset run behind a human review gate in the UI.

**New to this?** [How ArchLoop works](docs/how-it-works.md) follows one kernel through the real files and ends with 20 interview questions.

Built with AI assistance (Claude Code).

---

## Run It

```bash
git clone https://github.com/SAHIL-82/archloop.git && cd archloop
python3 -m venv backend/.venv && backend/.venv/bin/pip install -r backend/requirements.txt && backend/.venv/bin/uvicorn main:app --app-dir backend --port 8000
npm --prefix frontend ci && npm --prefix frontend run dev   # second terminal, same folder
```

Open **http://localhost:5173**. Use that exact origin: the backend's CORS policy allows no other. The first native run builds the C++ engine and generates the dataset, and CMake downloads Google Benchmark.

* **Needs:** `clang++` (C++17), `cmake`, `make`, Python 3.11+, and Node.js 20.19+ or 22.12+.
* **Agnes key:** optimization runs need `AGNES_API_KEY=...` in a `.env` file at the repo root (gitignored). Baseline timing, the negative control, and the simulator work without it.
* **Linux:** use Clang 21 and set `CC=clang CXX=clang++`, as [CI](.github/workflows/ci.yml) does. Google Benchmark 1.9.1 does not build with Clang 22 or later.
* **Optional `llvm-mca`:** `brew install llvm` on macOS. On Ubuntu, install `llvm-21` and add `/usr/lib/llvm-21/bin` to `PATH`.

---

## Verified Results

Every figure here comes from a file or CI run in this repo, except the static analysis table, which comes from running the repo's own analyzer.

**Tests:** 983 Python tests (149 backend, 834 simulator) plus the 8-case C++ verifier. [CI run at `cd76164`](https://github.com/SAHIL-82/archloop/actions/runs/52983355259):

| Runner | Passed | Skipped | Failed |
| :--- | :--- | :--- | :--- |
| macOS 26 (virtual Apple M1) | 978 | 5 | 0 |
| Ubuntu 26.04 (x86-64) | 914 | 69 | 0 |

**Native speed** (1M records, Google Benchmark medians, recorded in [`HANDOFF.md`](HANDOFF.md)):

| Variant | Median | Speedup vs. Baseline |
| :--- | :--- | :--- |
| Baseline AoS | 1.53 ms | 1.00× |
| One-shot (incl. AoS→SoA conversion) | 0.67 ms | 2.27× |
| Kernel-only (SoA pre-converted) | 0.24 ms | 6.45× |

These are for the project's first candidate kernel (commit `9b3ee7a`), which predates the Agnes backend. Agnes output varies between runs, so measure the current candidate with `bench_runner` ([below](#engine-only)).

**Static analysis** of the built-in `sum_above` sample, on Apple Silicon. "After" is the branchless rewrite in `test_asm_metrics_real_clang_before_after`, not an Agnes output:

| Static Metric | Before | After |
| :--- | :--- | :--- |
| Vectorized (Clang remark) | No | Width 2, interleaved 4 |
| Conditional branches (hot loop / function) | 9 / 15 | 1 / 5 |
| SIMD ops (hot loop / function) | 0 / 0 | 36 / 54 |
| `llvm-mca` block RThroughput (cycles) | 17.0 | 13.3 |
| `llvm-mca` IPC | 2.53 | 3.08 |

Both hot loops process 8 elements per iteration, because Clang unrolls the scalar one. The `llvm-mca` figures are per iteration, assume L1 hits, and depend on the toolchain (here Apple Clang 21 and `llvm-mca` 23.1.7). They do not replace native timing.

**Simulator accuracy** on Apple M3 (hardware counters, 15 kernels, [`calibration_report.json`](simulators/calibration/calibration_report.json)): mean absolute percentage error of **23.9%** overall and **25.6%** on L1 compute kernels, with the faster/slower direction right on **4/4** kernel pairs.

---

## Limits

* **One native workload.** Only the telemetry filter-and-aggregate kernel is built, verified, and timed. Your own C++ gets static analysis only.
* **The approval gate is in the UI.** `POST /api/execute` itself does not check for approval.
* **Not a sandbox.** See [Security Notes](#security-notes).
* **Cross-target runs have no timing.** On x86-64 Linux, the Snapdragon X and Mobile ARM64 targets do not compile, because their flags give Clang no `--target`.
* **Simulator output is directional.** Predicted speedups can be far off in size (`gemm`: predicted 32×, measured 12.8×). Only the M3 profile has a committed calibration; the x86-64 and Snapdragon profiles are unvalidated estimates.
* **CI coverage.** CI runs Ubuntu x86-64 and Apple Silicon macOS. It does not cover Intel Macs, Windows, WSL2, the frontend, or live Agnes calls.

CI skips tests the runner cannot support, and prints every reason in its summary:

| Runner | Skipped | Why |
| :--- | :--- | :--- |
| Ubuntu | 39 | No macOS SDK, so Apple targets have no C++ headers |
| Ubuntu | 22 | Need an Apple Silicon Mac (calibration, native tracing) |
| Ubuntu | 7 | Need an ARM64 host |
| macOS | 2 | Need a physical Mac: timings on the virtual runner are too noisy |
| macOS | 2 | Need a newer Clang than the runner's |
| Both | 1 each | No `AGNES_API_KEY`, so the live Agnes test does not run |

---

## Architecture

ArchLoop separates deterministic C++ execution from AI orchestration, static prediction, and human review:

| Layer | Directory | Tech Stack | Responsibility |
| :--- | :--- | :--- | :--- |
| **Execution Engine** | `/engine` | C++17, Clang (`-O3 -march=native`), CMake, Google Benchmark | Compiles `baseline_kernel.hpp` and `candidate_kernel.hpp`; runs deterministic dataset generation (`dataset_gen`), 8-case differential testing (`verifier`), real timing (`bench_runner`), and full-dataset execution (`executor`). |
| **Orchestration Backend** | `/backend` | Python, FastAPI, Agnes 3.0 Flash, `llvm-mca` | Probes host hardware (`hw_probe.py`), captures Clang vectorization remarks (`clang_runner.py`), runs bounded 3-attempt Agnes synthesis with HTTP 429 backoff (`agnes_client.py`), enforces static safety checks (`safety.py`) and a run lock (`orchestrator.py`), analyzes emitted `.s` assembly (`asm_metrics.py`, `custom_cpp.py`), and logs runtime failures (`failure_logger.py`). |
| **Silicon Simulator** | `/simulators` | Python, Clang assembly output | Predicts steady-state loop timing for Apple Silicon, Intel/AMD x86-64, and Snapdragon X Elite cores. Served by the backend under `/api/simulator`. |
| **Workbench UI** | `/frontend` | React, TypeScript, Tailwind CSS, Vite | Provides Showcase, Workbench, Benchmarks, and Failure Log views; displays side-by-side code diffs, before/after Clang remarks, static assembly metrics, `M records/s` benchmark tables, the Human Review Gate, and the **Test Run on Silicon Sim** panel. |

**Kernel contract:** Agnes may modify only `engine/include/candidate_kernel.hpp`. The baseline, negative control, telemetry types, and harness are read-only to it. Each run starts from the candidate on disk. The committed one is an optimized rewrite, not the stub; to start from scratch, use **Reset to Stub** or `cp backend/config/candidate_stub.hpp engine/include/candidate_kernel.hpp`.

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
   * Runs static Clang diagnostics and Agnes rewrites without fabricating or estimating native runtime timings. The verifier still checks the rewrite's logic on the host.

3. **Custom C++ Snippet — Static Analysis Only (No Execution)**
   * Accepts user-provided pure C++ compute functions up to **8 KB** using an explicit header allowlist (`<algorithm>`, `<array>`, `<cmath>`, `<cstddef>`, `<cstdint>`, `<cstring>`, `<limits>`, `<numeric>`, `<type_traits>`, `<vector>`).
   * Compiles strictly to assembly (`clang++ -std=c++17 -O3 -S`, 15 s timeout)—**never links or executes the binary**.
   * Extracts Clang vectorization width/interleave factors, hot-loop conditional branches vs. SIMD ops, and (when `llvm-mca` is installed) simulated **Block RThroughput** and **IPC**.
   * Flags suspected semantic drift via `-Wunused-parameter` checks and a negation-aware scan of Agnes's explanation and code comments, displaying an amber **Static Vectorization Only — Correctness Not Runtime-Tested (Execution Disabled for Safety)** banner.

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

* **Not modelled:** multiple cores, branch mispredicts on Apple and x86 profiles, thermals, and overlap between outer-loop iterations.
* **Toolchain:** Apple profiles need the macOS C++ headers, so on Linux code that includes them does not compile. The Zen 5 and Snapdragon profiles need a Clang that knows `znver5` and `oryon-1`; Clang 21 does.

```bash
sudo python3 -m simulators.calibration.run_calibration              # PMU counters (macOS)
python3 -m simulators.calibration.run_calibration --mode=wallclock  # no root
```

---

## Where Agnes 3.0 Flash Is Used

* **Bottleneck Diagnosis & Strategy:** Receives Clang `-Rpass-missed` / `-Rpass-analysis` remarks, target hardware profile details, optimization purpose (`Max Throughput`, `Low Memory / No-Copy`, `Power / Single-Core`), and optional user constraints.
* **Constrained Code Synthesis:** Generates structured JSON containing a concise technical diagnosis, strategy, hardware levers, assumptions, limitations, and portable C++17 code (raw SIMD intrinsics and unsafe system/I/O calls are rejected prior to compilation).
* **Bounded Retry Loop:** Up to **3 attempts** per run, feeding compiler errors, `verifier` mismatches, or speed-gate rejections back into the next attempt, with exponential backoff on HTTP 429 and 5xx responses (testable live via the UI's **Simulate HTTP 429** toggle).
* **Model Fallback:** Uses `agnes-3.0-flash`, falling back to `agnes-2.5-flash` if the first returns HTTP 404.
* **Full Traceability:** Every run surfaces attempt counts, token usage, estimated API cost (from the list prices in `agnes_client.py`), and raw failure details.

---

## Engine Only

The backend does this for you. To build, verify, and time the kernels by hand, run from the repo root:

```bash
cmake -S engine -B engine/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=clang++
cmake --build engine/build -j
mkdir -p datasets && ./engine/build/dataset_gen datasets/telemetry_1m.bin 1000000 42
./engine/build/verifier       # exit 0 means all 8 cases pass
./engine/build/bench_runner --benchmark_repetitions=5 --benchmark_report_aggregates_only=true
```

---

## API

| Endpoint | Purpose |
| :--- | :--- |
| `GET /api/system` | Host probe, targets, purposes, workloads, and kernel sources |
| `POST /api/baseline` | Clang remarks and, in Mode 1, baseline timing |
| `POST /api/optimize` | Bounded Agnes optimization run |
| `POST /api/custom_cpp` | Static analysis of a custom snippet |
| `POST /api/execute` | Full-dataset run (the UI calls it after approval) |
| `POST /api/reject` | Restore the stub candidate and rebuild |
| `GET /api/history` | Run history |
| `GET /api/failures` | Failure log (`limit`, `format=download`) |
| `GET /api/simulator/profiles` | Simulator processor profiles |
| `POST /api/simulator/run` | Pipeline view of one kernel |
| `POST /api/simulator/compare` | Before/after prediction for two kernels |

Run history and failures are written to `benchmarks/history.json` and `benchmarks/failures.jsonl` (both gitignored).

---

## Tests

Both Python suites use the backend virtual environment. Run from the repo root:

```bash
backend/.venv/bin/python -m pytest backend/tests -q      # one live Agnes call; skipped without an API key
backend/.venv/bin/python -m pytest simulators/tests -q
npm --prefix frontend run build && npm --prefix frontend run lint
```

**The backend tests overwrite `engine/include/candidate_kernel.hpp` with the stub.** Commit or back up your candidate first.

---

## Security Notes

* Never commit `.env` or print `AGNES_API_KEY`.
* The custom C++ validator and the simulator screening are blocklist/allowlist checks, **not a sandbox**. Run ArchLoop on a trusted machine, or inside a container or microVM, and do not expose the backend to a network.
* Mode 1 compiles and runs model-generated code on your machine after static safety checks.

---

## License

[MIT](LICENSE). The vendored LLVM scheduling model in `simulators/oryon/data/llvm/` keeps its own license (Apache-2.0 WITH LLVM-exception). The x86 instruction tables in `simulators/x86/data/uops/` are generated from [uops.info](https://uops.info) data.
