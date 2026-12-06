# HANDOFF: /engine (C++17, Release, -O3 -march=native)
1. Configure: `cmake -S engine -B engine/build -DCMAKE_BUILD_TYPE=Release`
2. Build: `cmake --build engine/build`
3. Dataset: `./engine/build/dataset_gen datasets/telemetry_1m.bin 1000000 42` (n in 1M..5M; .bin is gitignored)
4. Verify (run from repo root, exit 0 = all 7 pass): `./engine/build/verifier`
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
- `engine/include/candidate_kernel.hpp` is committed as a naive baseline-equivalent stub; Agnes optimizes from scratch. Reset anytime: `cp backend/config/candidate_stub.hpp engine/include/candidate_kernel.hpp`
- Mode 1 speed gate: candidate one-shot median must be < AoS baseline median (no comparison to any prior candidate).
- `benchmarks/history.json` is runtime state (gitignored).

# HANDOFF: failure recording
- Every failure is appended to `benchmarks/failures.jsonl` (gitignored runtime state; pytest uses a temp path via `ARCHLOOP_FAILURES_PATH`).
- Fields: timestamp_utc, run_id, stage, workload, target_id, purpose, attempt_number, error_code, summary, raw_details, tokens_used, approx_cost_usd.
- Stages: input_validation | baseline_compile | agnes_api | intrinsics_gate | candidate_compile | verifier | speed_gate | negative_control | execute | human_reject (+ internal_error).
- `GET /api/failures[?limit=N][&format=download]` -> `{total, counts_by_stage, failures[newest first]}`
- `POST /api/reject {run_id?, reason?}` -> logs `human_reject`, restores `candidate_kernel.hpp` from `backend/config/candidate_stub.hpp`, rebuilds.

# HANDOFF: /frontend (React + TS + Vite + Tailwind v4)
1. Install (once): `cd frontend && npm install`
2. Dev server (must be http://localhost:5173; backend CORS allows only that origin): `cd frontend && npm run dev`
3. Build / type-check: `cd frontend && npm run build`
4. Lint: `cd frontend && npm run lint`
5. Backend must be running at http://127.0.0.1:8000 (see /backend handoff); API base is set in `frontend/src/api/client.ts`
6. Workload "Invalid Input Test" intentionally sends an invalid workload to exercise the 400 + `input_validation` failure path
