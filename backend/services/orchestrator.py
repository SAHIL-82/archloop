"""Two-mode gating + bounded closed optimization loop. Only candidate_kernel.hpp is ever modified."""
import json
import os
import threading
import time
import uuid
from datetime import datetime, timezone

from . import clang_runner as cr
from . import failure_logger as fl
from .agnes_client import AgnesError, call_agnes
from .hw_probe import probe
from .safety import check_kernel
from .paths import CANDIDATE, DATASETS, HISTORY, INCLUDE, PROFILES, ROOT

STUB = ROOT / "backend" / "config" / "candidate_stub.hpp"

MAX_ATTEMPTS = 3
_lock = threading.Lock()
_hist_lock = threading.Lock()


class InvalidInput(ValueError):
    ctx: dict = {}  # request context for failure logging (set at the public entry points)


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


def _invalid(e, **ctx):
    e.ctx = ctx
    return e


class Busy(Exception):
    """Another run holds the build lock (HTTP 409)."""


def baseline(target_id, purpose, workload) -> dict:
    # Rebuilding deletes the engine binaries, so it must never overlap an optimize/execute/reject.
    if not _lock.acquire(blocking=False):
        raise Busy("another run is active; try again when it finishes")
    try:
        return _baseline(target_id, purpose, workload)
    finally:
        _lock.release()


def _baseline(target_id, purpose, workload) -> dict:
    ctx = dict(run_id=uuid.uuid4().hex[:12], workload=workload, target_id=target_id, purpose=purpose)
    try:
        profile, _ = resolve_selection(target_id, purpose, workload)
    except InvalidInput as e:
        raise _invalid(e, **ctx)
    host = probe()
    mode = mode_for(profile, host)
    res = {"target_id": target_id, "workload": workload, "mode": mode, "host": host}
    if workload == "negative_control":
        res["remarks"] = cr.check_remarks("negative_control", baseline_flags(profile, mode), emit_asm=(mode == 2 and profile["emit_asm"]))
        _log_compile(res["remarks"], ctx)
        res["timing"] = None
        return res
    res["remarks"] = cr.check_remarks("baseline", baseline_flags(profile, mode), emit_asm=(mode == 2 and profile["emit_asm"]))
    _log_compile(res["remarks"], ctx)
    if mode == 1:
        ds = cr.ensure_dataset(workload)
        b = cr.native_build()
        res["build"] = b
        if not b["ok"]:
            fl.log_failure("baseline_compile", "build_failed", "native build failed", b["errors"], **ctx)
        res["timing"] = cr.run_bench(ds) if b["ok"] else {"ok": False, "error": b["errors"]}
    else:
        res["timing"] = None
        res["timing_note"] = "Cross-target: timing disabled (no fake numbers)."
    return res


def _log_compile(rem, ctx, stage="baseline_compile"):
    if not rem["ok"]:
        err = rem["compile_errors"]
        fl.log_failure(stage, "timeout" if "timeout" in err else "compile_error", "clang remark compile failed", err, **ctx)


def _verifier_detail(report, v, workload):
    """Exact failing case names + a baseline-vs-candidate AggregateResult diff on the dataset."""
    cases = (report or {}).get("cases", {})
    failing = [k for k, val in cases.items() if val != "pass"]
    diff = {}
    try:
        ds = DATASETS / f"{workload}.bin"
        b, c = cr.run_executor("baseline", ds, 0), cr.run_executor("candidate", ds, 0)
        for k in ("valid_count", "sum_readings", "max_reading"):
            if b.get(k) != c.get(k):
                diff[k] = {"baseline": b.get(k), "candidate": c.get(k)}
    except Exception as e:
        diff = {"diff_unavailable": str(e)}
    return {"failing_cases": failing, "dataset_threshold0_diff": diff, "stderr": v.get("stderr", ""), "stdout": v.get("stdout", "")}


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


def _code_check(code: str):
    if len(code) > 60_000:
        return "candidate_code too large"
    for bad in ("arm_neon.h", "immintrin.h", "x86intrin.h", "emmintrin.h", "asm(", "__asm", "#pragma omp", "<thread>", "<omp.h>"):
        if bad in code:
            return f"forbidden construct '{bad}': use portable C++17 auto-vectorizable loops only (no intrinsics/asm/threads)"
    for need in ("run_candidate_oneshot", "run_candidate_soa", "SoAData", "to_soa"):
        if need not in code:
            return f"candidate_code must define {need}"
    return None


MIN_SPEEDUP_RATIO = 0.90  # one-shot must be <= 90% of baseline (>= 1.10x) to rule out timing noise


def _slower(new):
    """Mode 1 speed gate. Returns a message if the candidate is not convincingly faster than the AoS baseline:
    one-shot median must be <= baseline * 0.90 AND kernel-only median must be <= baseline."""
    if not new or not new.get("ok"):
        return "benchmark failed"
    m = new["median_ms"]
    base, one, ker = m["BM_Baseline_AoS"], m["BM_Candidate_OneShot"], m.get("BM_Candidate_KernelOnly")
    if one > base * MIN_SPEEDUP_RATIO:
        return (f"one-shot {one} ms is not at least 1.10x faster than baseline AoS {base} ms "
                f"(needs <= {round(base * MIN_SPEEDUP_RATIO, 4)} ms; smaller gains are timing noise).")
    if ker is None or ker > base:
        return f"kernel-only {ker} ms is slower than baseline AoS {base} ms."
    return None


def _restore(backup: str):
    CANDIDATE.write_text(backup)
    cr.native_build()  # keep binaries consistent with restored source (best effort)


def optimize(target_id, purpose, workload, user_constraint=None, simulate_429=False) -> dict:
    run_id = uuid.uuid4().hex[:12]
    try:
        profile, purp = resolve_selection(target_id, purpose, workload)
        if user_constraint is not None and (not isinstance(user_constraint, str) or len(user_constraint) > 500):
            raise InvalidInput("user_constraint must be a string up to 500 chars")
        if not _lock.acquire(blocking=False):
            raise InvalidInput("another optimization is already running")
    except InvalidInput as e:
        raise _invalid(e, run_id=run_id, workload=workload, target_id=target_id, purpose=purpose)
    try:
        return _optimize(profile, purp, workload, user_constraint, simulate_429, run_id)
    finally:
        _lock.release()


def _optimize(profile, purp, workload, constraint, simulate_429, run_id):
    host = probe()
    mode = mode_for(profile, host)
    run = {"run_id": run_id, "ts": datetime.now(timezone.utc).isoformat(), "target_id": profile["id"],
           "purpose": purp["id"], "workload": workload, "user_constraint": constraint, "simulate_429": simulate_429,
           "mode": mode, "host": host, "attempts": [], "outcome": None, "max_attempts": MAX_ATTEMPTS}

    base_ctx = dict(run_id=run_id, workload=workload, target_id=profile["id"], purpose=purp["id"])

    def fail(stage, code, summary, raw="", attempt=None, usage=None):
        fl.log_failure(stage, code, summary, raw, attempt_number=attempt, **base_ctx,
                       tokens_used=(usage["prompt_tokens"] + usage["completion_tokens"]) if usage else None,
                       approx_cost_usd=usage["approx_cost_usd"] if usage else None)

    def finish(outcome, **kw):
        run["outcome"] = outcome
        run.update(kw)
        append_history(run)
        return run

    if workload == "negative_control":
        rem = cr.check_remarks("negative_control", baseline_flags(profile, mode), emit_asm=(mode == 2 and profile["emit_asm"]))
        run["baseline_remarks"] = rem["remarks"]
        det = not rem["vectorized"] and any(r["kind"] in ("missed", "analysis") for r in rem["remarks"])
        _log_compile(rem, base_ctx)
        if det:
            fail("negative_control", "non_vectorizable", "negative control refused: loop-carried dependency is not vectorizable",
                 json.dumps(rem["remarks"]))
        return finish("negative_control_retained_baseline" if det else "negative_control_unexpected_vectorized",
                      detected_non_vectorizable=det, candidate_modified=False,
                      note="Loop-carried dependency (acc = acc*a + in[i]) cannot be vectorized; baseline retained, no AI call made.")

    backup = CANDIDATE.read_text()
    try:
        cr.ensure_dataset(workload)
        bflags = baseline_flags(profile, mode)
        base_rem = cr.check_remarks("baseline", bflags, emit_asm=(mode == 2 and profile["emit_asm"]))
        run["baseline_remarks"] = base_rem["remarks"]
        if not base_rem["ok"]:
            _log_compile(base_rem, base_ctx)
            return finish("baseline_compile_failed", candidate_modified=False, error=base_rem["compile_errors"])
        source, errors = backup, ""
        for attempt in range(1, MAX_ATTEMPTS + 1):
            att = {"attempt": attempt, "stage": "agnes"}
            run["attempts"].append(att)
            try:
                r = call_agnes(_prompt(profile, purp, constraint, base_rem["remarks"], source, errors, attempt), simulate_429=simulate_429,
                               ctx={**base_ctx, "attempt_number": attempt})
            except AgnesError as e:  # already logged (agnes_api) inside the client
                att.update(status="agnes_error", error=str(e))
                _restore(backup)
                return finish("agnes_unavailable_baseline_retained", candidate_modified=False, error=str(e))
            out, att["usage"] = r["output"], r["usage"]
            att["agnes"] = {k: v for k, v in out.items() if k != "candidate_code"}
            if not out["is_vectorizable"]:
                att["status"] = "not_vectorizable"
                _restore(backup)
                return finish("not_vectorizable_baseline_retained", candidate_modified=False)
            use = att["usage"]
            if not out["candidate_code"].strip():
                att.update(status="rejected", error="empty candidate_code")
                fail("agnes_api", "empty_candidate_code", "Agnes returned is_vectorizable=true with empty code", "", attempt, use)
                errors = "candidate_code was empty; return the COMPLETE header."
                continue
            unsafe = check_kernel(out["candidate_code"])
            if unsafe:  # rejected before it is written to disk or compiled
                att.update(status="rejected", error=unsafe)
                fail("safety_gate", "unsafe_pattern", unsafe, out["candidate_code"][:3000], attempt, use)
                errors = unsafe + ": the kernel must be pure computation (no process, file, network or asm access)."
                continue
            bad = _code_check(out["candidate_code"])
            if bad:
                att.update(status="rejected", error=bad)
                if bad.startswith("forbidden"):
                    fail("intrinsics_gate", "forbidden_construct", bad, out["candidate_code"][:3000], attempt, use)
                else:
                    fail("candidate_compile", "contract_violation", bad, "", attempt, use)
                errors = bad
                continue
            CANDIDATE.write_text(out["candidate_code"])  # the ONLY file ever written
            att["stage"] = "build"
            b = cr.native_build()
            if not b["ok"]:
                att.update(status="compile_error", error=b["errors"])
                fail("candidate_compile", "timeout" if "timeout" in b["errors"] else "compile_error", "candidate failed to compile", b["errors"], attempt, use)
                errors = "COMPILER ERRORS:\n" + b["errors"]
                source = out["candidate_code"]
                continue
            att["stage"] = "verify"
            v = cr.run_verifier(DATASETS / f"{workload}.bin")
            att["verifier"] = v["report"]
            if not v["ok"]:
                att.update(status="verifier_failed", error=(json.dumps(v["report"]) if v["report"] else v["stderr"] or v["stdout"]))
                det = _verifier_detail(v["report"], v, workload)
                fail("verifier", "verifier_failed", "verifier failed cases: " + ", ".join(det["failing_cases"] or ["(no report)"]),
                     json.dumps({"report": v["report"], **det}), attempt, use)
                errors = "VERIFIER FAILED (output must be bit-exact):\n" + att["error"]
                source = out["candidate_code"]
                continue
            att["stage"] = "remarks"
            cflags = bflags
            cand_rem = cr.check_remarks("candidate", cflags, emit_asm=(mode == 2 and profile["emit_asm"]))
            att["candidate_remarks"] = cand_rem["remarks"]
            if not cand_rem["ok"]:
                att.update(status="cross_compile_error", error=cand_rem["compile_errors"])
                fail("candidate_compile", "timeout" if "timeout" in cand_rem["compile_errors"] else "cross_compile_error",
                     "candidate failed target-flag compile", cand_rem["compile_errors"], attempt, use)
                errors = "COMPILER ERRORS (target flags):\n" + cand_rem["compile_errors"]
                source = out["candidate_code"]
                continue
            if mode == 1:
                att["stage"] = "bench"
                att["benchmark"] = cr.run_bench(DATASETS / f"{workload}.bin")
                slow = _slower(att["benchmark"])
                if slow:
                    att.update(status="verified_but_slower", error=slow)
                    fail("speed_gate", "not_faster_than_baseline", slow, json.dumps(att["benchmark"]), attempt, use)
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
        fail("internal_error", type(e).__name__, str(e))
        run["attempts"].append({"status": "internal_error", "error": f"{type(e).__name__}: {e}"})
        return finish("internal_error_restored", candidate_modified=False, error=str(e))


def execute(workload: str, threshold: int = 0) -> dict:
    ctx = dict(run_id=uuid.uuid4().hex[:12], workload=workload)
    if workload not in ("telemetry_1m", "telemetry_3m", "telemetry_5m"):
        raise _invalid(InvalidInput("workload must be telemetry_1m|telemetry_3m|telemetry_5m"), **ctx)
    if not isinstance(threshold, int) or not (-2**31 <= threshold < 2**31):
        raise _invalid(InvalidInput("threshold must be an int32"), **ctx)
    try:
        with _lock:
            ds = cr.ensure_dataset(workload)
            b = cr.native_build()
            if not b["ok"]:
                raise RuntimeError("build failed: " + b["errors"])
            base = cr.run_executor("baseline", ds, threshold)
            cand = cr.run_executor("candidate", ds, threshold)
    except Exception as e:
        fl.log_failure("execute", "execute_exception", str(e)[:300], str(e), **ctx)
        raise
    keys = ("valid_count", "sum_readings", "max_reading")
    for name, r in (("baseline", base), ("candidate", cand)):
        if not r.get("ok"):
            fl.log_failure("execute", "executor_failed", f"{name} executor failed", r.get("error", ""), **ctx)
    match = base.get("ok") and cand.get("ok") and all(base[k] == cand[k] for k in keys)
    if base.get("ok") and cand.get("ok") and not match:
        fl.log_failure("execute", "results_mismatch", "candidate result differs from baseline", json.dumps({"baseline": base, "candidate": cand}), **ctx)
    return {"workload": workload, "threshold": threshold, "ts": datetime.now(timezone.utc).isoformat(),
            "host": probe(), "baseline": base, "candidate": cand, "results_match": bool(match),
            "aggregate_result": {k: cand.get(k) for k in keys}}


def reject(run_id=None, reason=None) -> dict:
    """Human reject: log it and restore the naive stub so the workspace stays clean."""
    if reason is not None and (not isinstance(reason, str) or len(reason) > 500):
        raise InvalidInput("reason must be a string up to 500 chars")
    if not _lock.acquire(blocking=False):
        raise InvalidInput("an optimization is running; try again when it finishes")
    try:
        entry = next((r for r in read_history() if r.get("run_id") == run_id), {}) if run_id else {}
        CANDIDATE.write_text(STUB.read_text())
        b = cr.native_build()
    finally:
        _lock.release()
    rec = fl.log_failure("human_reject", "human_reject", reason or "rejected by user", reason or "", run_id=run_id,
                         workload=entry.get("workload"), target_id=entry.get("target_id"), purpose=entry.get("purpose"))
    return {"restored": True, "rebuild_ok": b["ok"], "record": rec}
