"""Two-mode gating + bounded closed optimization loop. Only candidate_kernel.hpp is ever modified."""
import json
import os
import threading
import time
import uuid
from datetime import datetime, timezone

from . import clang_runner as cr
from .agnes_client import AgnesError, call_agnes
from .hw_probe import probe
from .paths import CANDIDATE, DATASETS, HISTORY, INCLUDE, PROFILES

MAX_ATTEMPTS = 3
_lock = threading.Lock()
_hist_lock = threading.Lock()


class InvalidInput(ValueError):
    pass


def load_profiles() -> dict:
    return json.loads(PROFILES.read_text())


def resolve_selection(target_id, purpose, workload):
    p = load_profiles()
    if target_id not in p["targets"]:
        raise InvalidInput(f"unknown target_id '{target_id}'; valid: {list(p['targets'])}")
    if purpose not in p["purposes"]:
        raise InvalidInput(f"unknown purpose '{purpose}'; valid: {list(p['purposes'])}")
    if workload not in p["workloads"]:
        raise InvalidInput(f"unknown workload '{workload}'; valid: {p['workloads']}")
    return p["targets"][target_id], p["purposes"][purpose]


def target_matches_host(profile: dict, host: dict) -> bool:
    m = profile.get("host_match")
    return bool(m) and host["arch"] == m["arch"] and host["os"] in m["os"]


def mode_for(profile: dict, host: dict) -> int:
    return 1 if target_matches_host(profile, host) else 2


def _kernel_for(workload): return "negative_control" if workload == "negative_control" else "baseline"


def baseline_flags(profile, mode):
    return ["-O3", "-march=native"] if mode == 1 else profile["flags"]


def append_history(entry: dict):
    with _hist_lock:
        HISTORY.parent.mkdir(parents=True, exist_ok=True)
        try:
            h = json.loads(HISTORY.read_text())
        except Exception:
            h = []
        h.append(entry)
        tmp = HISTORY.with_suffix(".tmp")
        tmp.write_text(json.dumps(h, indent=2))
        tmp.replace(HISTORY)


def read_history() -> list:
    try:
        return json.loads(HISTORY.read_text())
    except Exception:
        return []


def baseline(target_id, purpose, workload) -> dict:
    profile, _ = resolve_selection(target_id, purpose, workload)
    host = probe()
    mode = mode_for(profile, host)
    res = {"target_id": target_id, "workload": workload, "mode": mode, "host": host}
    if workload == "negative_control":
        res["remarks"] = cr.check_remarks("negative_control", baseline_flags(profile, mode), emit_asm=(mode == 2 and profile["emit_asm"]))
        res["timing"] = None
        return res
    res["remarks"] = cr.check_remarks("baseline", baseline_flags(profile, mode), emit_asm=(mode == 2 and profile["emit_asm"]))
    if mode == 1:
        ds = cr.ensure_dataset(workload)
        b = cr.native_build()
        res["build"] = b
        res["timing"] = cr.run_bench(ds) if b["ok"] else {"ok": False, "error": b["errors"]}
    else:
        res["timing"] = None
        res["timing_note"] = "Cross-target: timing disabled (no fake numbers)."
    return res


def _prompt(profile, purpose, constraint, remarks, source, errors, attempt):
    rem = "\n".join(f"{r['file']}:{r['line']} {r['kind']}: {r['message']}" for r in remarks) or "(none)"
    p = (f"Target: {profile['label']} ({profile['arch']}, {profile['simd']}, {profile['cache_line_bytes']}B cache line)\n"
         f"Compiler flags: {' '.join(profile['flags'])}\nConstraints: {profile.get('constraints', 'none')}\n"
         f"Purpose: {purpose['label']} - {purpose['guidance']}\n"
         f"User constraint: {constraint or 'none'}\n\nBaseline loop (baseline_kernel.hpp) Clang remarks:\n{rem}\n\n"
         f"Current candidate_kernel.hpp:\n{source}\n")
    if errors:
        p += f"\nAttempt {attempt - 1} FAILED. Exact errors (fix them):\n{errors}\n"
    return p


def _valid_code(code: str):
    if len(code) > 60_000:
        return "candidate_code too large"
    for bad in ("arm_neon.h", "immintrin.h", "x86intrin.h", "emmintrin.h", "asm(", "__asm", "#pragma omp", "<thread>", "<omp.h>"):
        if bad in code:
            return f"forbidden construct '{bad}': use portable C++17 auto-vectorizable loops only (no intrinsics/asm/threads)"
    for need in ("run_candidate_oneshot", "run_candidate_soa", "SoAData", "to_soa"):
        if need not in code:
            return f"candidate_code must define {need}"
    return None


def _slower(new, prior):
    """Return a message if the new candidate is not faster than baseline AoS or the installed candidate (one-shot median)."""
    if not new or not new.get("ok"):
        return "benchmark failed"
    m = new["median_ms"]
    if m["BM_Candidate_OneShot"] >= m["BM_Baseline_AoS"]:
        return f"one-shot {m['BM_Candidate_OneShot']} ms is not faster than baseline AoS {m['BM_Baseline_AoS']} ms."
    if prior and prior.get("ok"):
        p = prior["median_ms"]
        if m["BM_Candidate_OneShot"] >= p["BM_Candidate_OneShot"] or m["BM_Candidate_KernelOnly"] >= p["BM_Candidate_KernelOnly"]:
            return (f"one-shot {m['BM_Candidate_OneShot']} ms / kernel-only {m['BM_Candidate_KernelOnly']} ms vs current "
                    f"{p['BM_Candidate_OneShot']} / {p['BM_Candidate_KernelOnly']} ms.")
    return None


def _restore(backup: str):
    CANDIDATE.write_text(backup)
    cr.native_build()  # keep binaries consistent with restored source (best effort)


def optimize(target_id, purpose, workload, user_constraint=None, simulate_429=False) -> dict:
    profile, purp = resolve_selection(target_id, purpose, workload)
    if user_constraint is not None and (not isinstance(user_constraint, str) or len(user_constraint) > 500):
        raise InvalidInput("user_constraint must be a string up to 500 chars")
    if not _lock.acquire(blocking=False):
        raise InvalidInput("another optimization is already running")
    try:
        return _optimize(profile, purp, workload, user_constraint, simulate_429)
    finally:
        _lock.release()


def _optimize(profile, purp, workload, constraint, simulate_429):
    host = probe()
    mode = mode_for(profile, host)
    run = {"run_id": uuid.uuid4().hex[:12], "ts": datetime.now(timezone.utc).isoformat(), "target_id": profile["id"],
           "purpose": purp["id"], "workload": workload, "user_constraint": constraint, "simulate_429": simulate_429,
           "mode": mode, "host": host, "attempts": [], "outcome": None, "max_attempts": MAX_ATTEMPTS}

    def finish(outcome, **kw):
        run["outcome"] = outcome
        run.update(kw)
        append_history(run)
        return run

    if workload == "negative_control":
        rem = cr.check_remarks("negative_control", baseline_flags(profile, mode), emit_asm=(mode == 2 and profile["emit_asm"]))
        run["baseline_remarks"] = rem["remarks"]
        det = not rem["vectorized"] and any(r["kind"] in ("missed", "analysis") for r in rem["remarks"])
        return finish("negative_control_retained_baseline" if det else "negative_control_unexpected_vectorized",
                      detected_non_vectorizable=det, candidate_modified=False,
                      note="Loop-carried dependency (acc = acc*a + in[i]) cannot be vectorized; baseline retained, no AI call made.")

    backup = CANDIDATE.read_text()
    try:
        cr.ensure_dataset(workload)
        bflags = baseline_flags(profile, mode)
        base_rem = cr.check_remarks("baseline", bflags, emit_asm=(mode == 2 and profile["emit_asm"]))
        run["baseline_remarks"] = base_rem["remarks"]
        source, errors = backup, ""
        prior = None
        if mode == 1:  # speed gate reference: the currently installed candidate
            if cr.native_build()["ok"]:
                prior = cr.run_bench(DATASETS / f"{workload}.bin")
            run["prior_benchmark"] = prior
        for attempt in range(1, MAX_ATTEMPTS + 1):
            att = {"attempt": attempt, "stage": "agnes"}
            run["attempts"].append(att)
            try:
                r = call_agnes(_prompt(profile, purp, constraint, base_rem["remarks"], source, errors, attempt), simulate_429=simulate_429)
            except AgnesError as e:
                att.update(status="agnes_error", error=str(e))
                _restore(backup)
                return finish("agnes_unavailable_baseline_retained", candidate_modified=False, error=str(e))
            out, att["usage"] = r["output"], r["usage"]
            att["agnes"] = {k: v for k, v in out.items() if k != "candidate_code"}
            if not out["is_vectorizable"]:
                att["status"] = "not_vectorizable"
                _restore(backup)
                return finish("not_vectorizable_baseline_retained", candidate_modified=False)
            bad = _valid_code(out["candidate_code"])
            if bad:
                att.update(status="rejected", error=bad)
                errors = bad
                continue
            CANDIDATE.write_text(out["candidate_code"])  # the ONLY file ever written
            att["stage"] = "build"
            b = cr.native_build()
            if not b["ok"]:
                att.update(status="compile_error", error=b["errors"])
                errors = "COMPILER ERRORS:\n" + b["errors"]
                source = out["candidate_code"]
                continue
            att["stage"] = "verify"
            v = cr.run_verifier()
            att["verifier"] = v["report"]
            if not v["ok"]:
                att.update(status="verifier_failed", error=(json.dumps(v["report"]) if v["report"] else v["stderr"] or v["stdout"]))
                errors = "VERIFIER FAILED (output must be bit-exact):\n" + att["error"]
                source = out["candidate_code"]
                continue
            att["stage"] = "remarks"
            cflags = bflags
            cand_rem = cr.check_remarks("candidate", cflags, emit_asm=(mode == 2 and profile["emit_asm"]))
            att["candidate_remarks"] = cand_rem["remarks"]
            if not cand_rem["ok"]:
                att.update(status="cross_compile_error", error=cand_rem["compile_errors"])
                errors = "COMPILER ERRORS (target flags):\n" + cand_rem["compile_errors"]
                source = out["candidate_code"]
                continue
            if mode == 1:
                att["stage"] = "bench"
                att["benchmark"] = cr.run_bench(DATASETS / f"{workload}.bin")
                slow = _slower(att["benchmark"], prior)
                if slow:
                    att.update(status="verified_but_slower", error=slow)
                    errors = "VERIFIED BUT NOT FASTER: " + slow + " Try a different, simpler strategy that reduces work per element."
                    source = out["candidate_code"]
                    continue
            else:
                att["benchmark"] = None
                att["timing_note"] = "Cross-target: timing disabled; host logic verified only."
            att["status"] = "verified"
            return finish("verified", candidate_modified=True, final_attempt=attempt,
                          candidate_code=out["candidate_code"], benchmark=att["benchmark"])
        _restore(backup)
        return finish("failed_all_attempts_restored", candidate_modified=False, error=errors)
    except Exception as e:
        _restore(backup)
        run["attempts"].append({"status": "internal_error", "error": f"{type(e).__name__}: {e}"})
        return finish("internal_error_restored", candidate_modified=False, error=str(e))


def execute(workload: str, threshold: int = 0) -> dict:
    if workload not in ("telemetry_1m", "telemetry_3m", "telemetry_5m"):
        raise InvalidInput("workload must be telemetry_1m|telemetry_3m|telemetry_5m")
    if not isinstance(threshold, int) or not (-2**31 <= threshold < 2**31):
        raise InvalidInput("threshold must be an int32")
    with _lock:
        ds = cr.ensure_dataset(workload)
        b = cr.native_build()
        if not b["ok"]:
            raise RuntimeError("build failed: " + b["errors"])
        base = cr.run_executor("baseline", ds, threshold)
        cand = cr.run_executor("candidate", ds, threshold)
    keys = ("valid_count", "sum_readings", "max_reading")
    match = base.get("ok") and cand.get("ok") and all(base[k] == cand[k] for k in keys)
    return {"workload": workload, "threshold": threshold, "ts": datetime.now(timezone.utc).isoformat(),
            "host": probe(), "baseline": base, "candidate": cand, "results_match": bool(match),
            "aggregate_result": {k: cand.get(k) for k in keys}}
