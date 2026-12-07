"""Append-only JSONL failure log (benchmarks/failures.jsonl). Never raises into callers; never records secrets."""
import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

from .paths import ROOT

DEFAULT_PATH = ROOT / "benchmarks" / "failures.jsonl"
STAGES = ("input_validation", "baseline_compile", "agnes_api", "safety_gate", "intrinsics_gate", "candidate_compile", "verifier",
          "speed_gate", "negative_control", "execute", "human_reject", "internal_error")
_lock = threading.Lock()
MAX_RAW = 8000


def path() -> Path:
    """Override with ARCHLOOP_FAILURES_PATH (used by pytest to stay isolated)."""
    return Path(os.environ.get("ARCHLOOP_FAILURES_PATH") or DEFAULT_PATH)


def log_failure(stage, error_code, summary, raw_details="", *, run_id=None, workload=None, target_id=None,
                purpose=None, attempt_number=None, tokens_used=None, approx_cost_usd=None) -> dict:
    rec = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "stage": stage if stage in STAGES else "internal_error",
        "workload": workload, "target_id": target_id, "purpose": purpose,
        "attempt_number": attempt_number,
        "error_code": str(error_code),
        "summary": str(summary)[:500],
        "raw_details": (raw_details if isinstance(raw_details, str) else json.dumps(raw_details, default=str))[:MAX_RAW],
        "tokens_used": tokens_used,
        "approx_cost_usd": approx_cost_usd,
    }
    try:
        p = path()
        with _lock:
            p.parent.mkdir(parents=True, exist_ok=True)
            with open(p, "a") as f:
                f.write(json.dumps(rec) + "\n")
    except Exception:
        pass  # logging must never break the request
    return rec


def read_failures(limit: int | None = None) -> dict:
    recs = []
    try:
        with open(path()) as f:
            for ln in f:
                try:
                    recs.append(json.loads(ln))
                except json.JSONDecodeError:
                    continue
    except FileNotFoundError:
        pass
    recs.reverse()  # newest first
    counts: dict = {}
    for r in recs:
        counts[r["stage"]] = counts.get(r["stage"], 0) + 1
    return {"total": len(recs), "counts_by_stage": counts, "failures": recs[:limit] if limit else recs}
