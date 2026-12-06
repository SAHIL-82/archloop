# ArchLoop

## Structure
- `/engine` — C++17 + CMake + Google Benchmark
- `/backend` — FastAPI + Agnes 3.0 Flash
- `/frontend` — React + TypeScript

## Locked kernel contract
- Agnes AI may ONLY modify `engine/include/candidate_kernel.hpp`.
- All other files (baseline, negative control, telemetry types, harness) are read-only to Agnes.

## Secrets
- Never read, print, expose, or commit `.env` or `AGNES_API_KEY`.

## Workflow
- Always run builds/tests after creating or changing files.
- Keep responses concise.
