"""Custom C++ snippet, STATIC analysis only. User code is validated, compiled to assembly (-S) with a 15s timeout,
and NEVER linked or executed. Agnes rewrites it; each rewrite is re-validated and re-compiled (max 3 attempts)."""
import re
import tempfile
import uuid
from pathlib import Path

from . import asm_metrics as am
from . import clang_runner as cr
from . import failure_logger as fl
from .agnes_client import CUSTOM_CPP_SYSTEM_PROMPT, AgnesError, call_agnes
from .orchestrator import InvalidInput, MAX_ATTEMPTS, _invalid, mode_for, resolve_selection
from .hw_probe import probe
from .safety import find_blocked

MAX_BYTES = 8 * 1024
ASM_NOTE = ("Static assembly metrics are estimates that assume L1 cache hits and an idealized pipeline; they do not replace "
            "Mode 1 runtime benchmarks. Scalar loops report 1 element/iteration from Clang's remarks even if Clang unrolled them, "
            "so compare llvm-mca figures per loop iteration, not per element.")
BADGE = "Static Vectorization Only — Correctness Not Runtime-Tested (Execution Disabled for Safety)"
ALLOWED_HEADERS = {"cstdint", "cstddef", "cmath", "algorithm", "numeric", "vector", "array", "cstring", "limits", "type_traits"}

SAMPLE = """#include <cstddef>
#include <cstdint>

struct Sample { int32_t value; int32_t valid; };

// Sum and count of valid samples above a threshold (branchy AoS conditional reduction).
int64_t sum_above(const Sample* s, std::size_t n, int32_t threshold, int64_t* count) {
    int64_t total = 0, hits = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (s[i].valid != 0 && s[i].value > threshold) {
            total += s[i].value;
            hits += 1;
        }
    }
    *count = hits;
    return total;
}
"""

_BLOCKED_DIRECTIVES = r"#\s*(pragma|embed|import|include_next|warning|error)\b"


def validate(code) -> str | None:
    """Return a violation message, or None if the snippet is acceptable."""
    if not isinstance(code, str) or not code.strip():
        return "code must be a non-empty string"
    if len(code.encode("utf-8", "replace")) > MAX_BYTES:
        return f"code exceeds {MAX_BYTES} bytes"
    bad = find_blocked(code)
    if bad:
        return bad
    m = re.search(_BLOCKED_DIRECTIVES, code)
    if m:
        return f"blocked pattern '{m.group(0)}' (unsafe preprocessor directive)"
    for m in re.finditer(r"^\s*#\s*include\s*(.*)$", code, re.M):
        arg = m.group(1).strip()
        hm = re.fullmatch(r"<([\w./]+)>", arg)
        if not hm or hm.group(1) not in ALLOWED_HEADERS:
            return f"blocked #include {arg} (allowed: {', '.join('<' + h + '>' for h in sorted(ALLOWED_HEADERS))})"
    if re.search(r"^\s*#\s*(?!include\b|define\b|ifn?def\b|if\b|else\b|elif\b|endif\b|undef\b)\w", code, re.M):
        return "unsupported preprocessor directive"
    return None


def target_flags(profile: dict) -> list[str]:
    """Profile flags without any output-mode flags (we always add -S ourselves; never -c / link)."""
    return [f for f in profile["flags"] if f not in ("-S", "-c")]


def compile_to_asm(code: str, flags: list[str]) -> dict:
    """clang++ -S only: no linking, no execution. Output asm is discarded with the temp dir."""
    with tempfile.TemporaryDirectory(prefix="archloop_custom_") as td:
        src, out = Path(td) / "snippet.cpp", Path(td) / "out.s"
        src.write_text(code)
        cmd = ["clang++", "-std=c++17", *flags, "-S", "-Wunused-parameter", *cr.REMARK_FLAGS, "-x", "c++", str(src), "-o", str(out)]
        rc, _, err = cr._run(cmd, cwd=td, timeout=cr.TIMEOUT_S)
        remarks = cr.parse_remarks(err)
        errors = "\n".join(l for l in err.splitlines() if "error" in l or "timeout" in l)[:4000]
        return {"ok": rc == 0, "flags": flags, "remarks": remarks,
                "vectorized": any(r["kind"] == "vectorized" for r in remarks),
                "unused_params": sorted(set(re.findall(r"unused parameter '(\w+)'", err))),
                "compile_errors": errors if rc != 0 else "",
                "asm": out.read_text() if rc == 0 and out.exists() else ""}  # internal: parsed for metrics, never returned or run


_DRIFT_TEXT = re.compile(
    r"(semantic(s)?\s+(change|difference|drift|differ)|chang\w*\s+(the\s+)?(semantic|behaviou?r|result|output)|alter\w*\s+(the\s+)?(semantic|behaviou?r|result|output)"
    r"|no longer (honou?r|use|check|stop|exit|respect)|not (semantically )?(equivalent|identical)|differ\w* from the original"
    r"|(drop|remov|ignor|eliminat)\w*\s+(the\s+)?(early[- ]exit|break|condition|parameter|argument|limit|threshold)|early[- ]exit\s+(is\s+)?(removed|dropped|eliminated))", re.I)


# A negator shortly before a match, in the same clause, turns it into an assurance ("without changing the result").
_NEGATED = re.compile(r"(\b(without|not|never|no|nor|neither|nothing|avoid\w*|rather than|instead of)\b|n['\u2019]t\b)(\s+[\w-]+){0,3}\s*$", re.I)
_CLAUSE = re.compile(r"[.;:,!?()\n]|\b(?:but|however|and|so|which|although|though|because)\b", re.I)


def _claims_drift(text: str):
    """First match that is not negated, or None."""
    for m in _DRIFT_TEXT.finditer(text):
        if not _NEGATED.search(_CLAUSE.split(text[:m.start()])[-1]):
            return m
    return None


def semantic_drift(original: dict, new: dict, new_code: str, agnes: dict) -> list[str]:
    """Reasons the rewrite may not preserve semantics (empty list = none detected). Heuristic, not a proof."""
    reasons = [f"parameter '{p}' is unused in the rewrite but used in the original"
               for p in new["unused_params"] if p not in original["unused_params"]]
    prose = ". ".join([agnes.get("diagnosis", ""), agnes.get("strategy", "")] + list(agnes.get("assumptions", [])) + list(agnes.get("limitations", []))
                     + re.findall(r"//[^\n]*|/\*.*?\*/", new_code, re.S))
    m = _claims_drift(prose)
    if m:
        reasons.append(f"Agnes text/comments indicate a semantic change: '{m.group(0)}'")
    return reasons


def _fmt(remarks):
    return "\n".join(f"line {r['line']} {r['kind']}: {r['message']}" for r in remarks) or "(none)"


def _prompt(profile, purpose, constraint, code, rem, errors, attempt):
    p = (f"Target: {profile['label']} ({profile['arch']}, {profile['simd']}, {profile['cache_line_bytes']}B cache line)\n"
         f"Compiler flags: {' '.join(target_flags(profile))} -S\nPurpose: {purpose['label']} - {purpose['guidance']}\n"
         f"User constraint: {constraint or 'none'}\n\nClang loop-vectorize remarks for the snippet below:\n{_fmt(rem)}\n\n"
         f"Snippet:\n{code}\n")
    if errors:
        p += f"\nAttempt {attempt - 1} FAILED. Fix exactly this:\n{errors}\n"
    return p


def analyze(target_id, purpose, code, user_constraint=None) -> dict:
    run_id = uuid.uuid4().hex[:12]
    ctx = dict(run_id=run_id, workload="custom_cpp_static", target_id=target_id, purpose=purpose)
    try:
        profile, purp = resolve_selection(target_id, purpose, "telemetry_1m")
        if user_constraint is not None and (not isinstance(user_constraint, str) or len(user_constraint) > 500):
            raise InvalidInput("user_constraint must be a string up to 500 chars")
        bad = validate(code)
        if bad:
            raise InvalidInput(f"custom C++ rejected: {bad}")
    except InvalidInput as e:
        raise _invalid(e, **ctx)

    flags = target_flags(profile)
    res = {"run_id": run_id, "workload": "custom_cpp_static", "target_id": target_id, "purpose": purpose, "badge": BADGE,
           "execution_disabled": True, "mode": mode_for(profile, probe()), "flags": flags + ["-S"],
           "before_code": code, "after_code": None, "semantic_drift_warning": [], "before_remarks": [], "after_remarks": [], "before_asm_metrics": None, "after_asm_metrics": None, "asm_evidence_note": ASM_NOTE, "attempts": [], "agnes": None}

    def fail(stage, ecode, summary, raw="", attempt=None, usage=None):
        fl.log_failure(stage, ecode, summary, raw, attempt_number=attempt, **ctx,
                       tokens_used=(usage["prompt_tokens"] + usage["completion_tokens"]) if usage else None,
                       approx_cost_usd=usage["approx_cost_usd"] if usage else None)

    before = compile_to_asm(code, flags)
    res["before_remarks"] = before["remarks"]
    if before["ok"]:
        res["before_asm_metrics"] = am.compute(before["asm"], before["remarks"], target_id)
    if not before["ok"]:
        fail("baseline_compile", "timeout" if "timeout" in before["compile_errors"] else "compile_error",
             "custom snippet failed to compile", before["compile_errors"])
        res.update(outcome="snippet_compile_failed", error=before["compile_errors"])
        return res

    source, errors = code, ""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        att = {"attempt": attempt}
        res["attempts"].append(att)
        try:
            r = call_agnes(_prompt(profile, purp, user_constraint, source, before["remarks"], errors, attempt),
                           ctx={**ctx, "attempt_number": attempt}, system_prompt=CUSTOM_CPP_SYSTEM_PROMPT)
        except AgnesError as e:  # logged inside the client
            att.update(status="agnes_error", error=str(e))
            res.update(outcome="agnes_unavailable_original_retained", error=str(e))
            return res
        out, use = r["output"], r["usage"]
        att["usage"] = use
        res["agnes"] = {k: v for k, v in out.items() if k != "candidate_code"}
        if not out["is_vectorizable"]:
            att["status"] = "not_vectorizable"
            res.update(outcome="not_vectorizable_original_retained")
            return res
        new = out["candidate_code"]
        bad = validate(new)
        if bad:
            att.update(status="rejected", error=bad)
            fail("input_validation", "unsafe_agnes_code", f"Agnes code rejected: {bad}", new[:3000], attempt, use)
            errors = f"Rejected: {bad}"
            continue
        after = compile_to_asm(new, flags)
        att["remarks"] = after["remarks"]
        res["after_code"], res["after_remarks"] = new, after["remarks"]
        res["after_asm_metrics"] = am.compute(after["asm"], after["remarks"], target_id) if after["ok"] else None
        if not after["ok"]:
            att.update(status="compile_error", error=after["compile_errors"])
            fail("candidate_compile", "timeout" if "timeout" in after["compile_errors"] else "compile_error",
                 "Agnes rewrite failed to compile", after["compile_errors"], attempt, use)
            errors, source = "COMPILER ERRORS:\n" + after["compile_errors"], new
            continue
        if not after["vectorized"]:
            att.update(status="not_vectorized", error="no loop vectorized")
            fail("candidate_compile", "not_vectorized", "Agnes rewrite compiled but no loop was vectorized", _fmt(after["remarks"]), attempt, use)
            errors, source = "NOT VECTORIZED. Clang remarks:\n" + _fmt(after["remarks"]), new
            continue
        drift = semantic_drift(before, after, new, out)
        if drift:
            att.update(status="semantic_drift", error="; ".join(drift))
            res["semantic_drift_warning"] = sorted(set(res.get("semantic_drift_warning", []) + drift))
            fail("candidate_compile", "semantic_drift_warning", "possible semantic drift in Agnes rewrite", "; ".join(drift), attempt, use)
            errors, source = ("SEMANTIC DRIFT DETECTED: " + "; ".join(drift) + ". Preserve behavior EXACTLY (same parameters, conditions, early exits, outputs). "
                              "If that is impossible, return is_vectorizable=false."), new
            continue
        att["status"] = "vectorized"
        res.update(outcome="static_vectorized_unverified", final_attempt=attempt)
        return res
    res.update(outcome="failed_all_attempts", error=errors)
    return res
