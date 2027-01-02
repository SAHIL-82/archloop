# HANDOFF: /engine (C++17, Release, -O3 -march=native)
1. Configure: `cmake -S engine -B engine/build -DCMAKE_BUILD_TYPE=Release`
2. Build: `cmake --build engine/build`
3. Dataset: `./engine/build/dataset_gen datasets/telemetry_1m.bin 1000000 42` (n in 1M..5M; .bin is gitignored)
4. Verify (run from repo root, exit 0 = all 8 pass; `ARCHLOOP_DATASET` selects the dataset): `./engine/build/verifier`
5. Bench: `./engine/build/bench_runner --benchmark_repetitions=5 --benchmark_report_aggregates_only=true --benchmark_format=json`
6. Bench dataset override: `ARCHLOOP_DATASET=path.bin` (default `datasets/telemetry_1m.bin`)
7. Execute: `./engine/build/executor <baseline|candidate> datasets/telemetry_1m.bin <threshold>` -> JSON valid_count, sum_readings, max_reading, wall_ms
8. Filter rule: `valid != 0 && reading > threshold`; sum is int64; max is INT32_MIN if none pass
9. Agnes may ONLY edit `engine/include/candidate_kernel.hpp` (entry points: `run_candidate_oneshot`, `run_candidate_soa`)
10. Baseline (1M, median): AoS 1.53 ms, one-shot 0.67 ms (2.27x), kernel-only 0.24 ms (6.45x)

# HANDOFF: /backend (FastAPI orchestrator)
1. Setup (once): `python3 -m venv backend/.venv && backend/.venv/bin/pip install -r backend/requirements.txt`
2. Secrets: `AGNES_API_KEY` in repo-root `.env` (gitignored; never print/commit)
3. Run server (from repo root): `cd backend && .venv/bin/uvicorn main:app --host 127.0.0.1 --port 8000 --reload`
4. Tests (from repo root): `cd backend && .venv/bin/pytest -q` (includes 1 live Agnes call; skipped if no key)
5. Endpoints: GET /api/system, POST /api/baseline, POST /api/optimize, POST /api/execute, GET /api/history
6. Run history: `benchmarks/history.json`; CORS allows http://localhost:5173

# HANDOFF: demo defaults
- `engine/include/candidate_kernel.hpp` is committed as an optimized rewrite, not the stub; each run starts from the candidate on disk. To have Agnes optimize from scratch, reset to the naive baseline-equivalent stub: `cp backend/config/candidate_stub.hpp engine/include/candidate_kernel.hpp`
- Mode 1 speed gate: candidate one-shot median must be <= AoS baseline median * 0.90 (>= 1.10x, rules out timing noise) AND kernel-only median <= AoS baseline median (no comparison to any prior candidate).
- `/api/system` also returns `negative_control_source` (UI shows it in the left diff pane for the negative-control workload), `custom_cpp_sample`, `custom_cpp_max_bytes`.
- Agnes `diagnosis`/`strategy` are prompted to be 2-3 technical sentences, no meta-commentary.
- `benchmarks/history.json` is runtime state (gitignored).

# HANDOFF: failure recording
- Every failure is appended to `benchmarks/failures.jsonl` (gitignored runtime state; pytest uses a temp path via `ARCHLOOP_FAILURES_PATH`).
- Fields: timestamp_utc, run_id, stage, workload, target_id, purpose, attempt_number, error_code, summary, raw_details, tokens_used, approx_cost_usd.
- Stages: input_validation | baseline_compile | agnes_api | safety_gate | intrinsics_gate | candidate_compile | verifier | speed_gate | negative_control | execute | human_reject (+ internal_error).
- `GET /api/failures[?limit=N][&format=download]` -> `{total, counts_by_stage, failures[newest first]}`
- `POST /api/reject {run_id?, reason?}` -> logs `human_reject`, restores `candidate_kernel.hpp` from `backend/config/candidate_stub.hpp`, rebuilds.

# HANDOFF: /frontend (React + TS + Vite + Tailwind v4)
1. Install (once): `cd frontend && npm install`
2. Dev server (must be http://localhost:5173; backend CORS allows only that origin): `cd frontend && npm run dev`
3. Build / type-check: `cd frontend && npm run build`
   - Design: `frontend/DESIGN.md` (ink-polarity dark theme, Geist/Geist Mono via @fontsource-variable, shared `.btn`/`.field`/`.eyebrow`/`.surface` classes in `src/index.css`). Crimson `#ED2024` = primary accent; emerald `#10B981` ONLY for verified-pass states (verified speedup, verifier score, exact-match badge, validated trust badge).
   - Browser checks: `playwright-cli` at 1280x720 / 1440x900; `.playwright*/` is gitignored. Invalid Input Test logs an expected HTTP 400 console line.
   - Layout: sticky navbar (`Header.tsx`, theme toggle, scroll-spy) -> `Showcase` hero (`components/showcase/`: OrbitStage, ChipImage, Watermark, ProcessorDock, per-target art in `targets.ts`; chip PNGs in `public/chips/<target_id>.png`) -> `#workbench` (all original panels, unchanged logic). `cfg.target_id` in `App.tsx` is the single source of truth for hero dock, CTA and ConfigBar.
   - Theme: Stealth Dark default / Studio Light via `data-theme="light"` on `<html>` (`lib/theme.ts`, persisted in localStorage `archloop-theme`, applied pre-paint in `index.html`). Components use semantic tokens only (`bg-card`, `text-ink`, ...); add new colors as `--t-*` vars in both themes in `src/index.css`. Motion respects `prefers-reduced-motion` (`MotionConfig` + `useReducedMotion`).
4. Lint: `cd frontend && npm run lint`
5. Backend must be running at http://127.0.0.1:8000 (see /backend handoff); API base is set in `frontend/src/api/client.ts`
6. Workload "Invalid Input Test" intentionally sends an invalid workload to exercise the 400 + `input_validation` failure path

# HANDOFF: custom C++ static mode (`custom_cpp_static`)
- `POST /api/custom_cpp {target_id, purpose, code, user_constraint?}` (backend/services/custom_cpp.py). Not a `/api/optimize` workload.
- Validation (-> 400 + `input_validation` log): <= 8 KB; blocks system/popen/fork/exec*/asm/filesystem/fstream/cstdlib, #pragma/#embed, quoted or non-allowlisted #includes (allowlist: cstdint cstddef cmath algorithm numeric vector array cstring limits type_traits). Agnes output is re-validated the same way.
- Compiles ONLY via `clang++ -std=c++17 <target flags> -S -Rpass*=loop-vectorize` (15s timeout, temp dir). Never linked, never executed.
- Up to 3 Agnes attempts; retries on compile error or no vectorized loop. Returns before/after code + remarks, `badge` ("Static Vectorization Only — Correctness Not Runtime-Tested"), `execution_disabled: true`, `semantic_drift_warning[]`. Success outcome is `static_vectorized_unverified` (never called "verified": nothing is executed).
- Semantic-drift guard (heuristic, not a proof): rewrite compiled with `-Wunused-parameter`; a parameter used originally but unused in the rewrite, or Agnes text/comments admitting a behavior change, rejects the attempt (`candidate_compile`/`semantic_drift_warning` logged) and shows an amber banner. Prompt forbids any semantic change (return is_vectorizable=false instead).
- Static asm evidence (`backend/services/asm_metrics.py`, response fields `before_asm_metrics`/`after_asm_metrics`/`asm_evidence_note`): parses the emitted `.s` text only (asm itself is never returned): elements/iteration (remark width x interleave), conditional branches and SIMD ops (hot loop and whole function; ARM64 Apple/Linux syntax + x86), and optional `llvm-mca` on the hot loop (`PATH` or `/opt/homebrew/opt/llvm/bin/llvm-mca`; mapped targets: apple_silicon, intel_x86, mobile_arm64; omitted silently if missing/failing). Estimates assume L1 hits; they don't replace Mode 1 benchmarks.
- Default sample: branchy AoS conditional reduction (`sum_above`); Clang reports missed (cost model) as written, vectorizes when rewritten branchlessly.
- UI: Approve & Run Full Dataset is permanently disabled in this mode (tooltip: arbitrary C++ execution needs OS/microVM sandboxing).
- Not a security sandbox: the validator is a blocklist and clang parses untrusted input; treat as best-effort until run in a container/microVM.
