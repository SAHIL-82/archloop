"""Agnes AI client (OpenAI-compatible). Never logs or returns the API key."""
import json
import os
import time

from dotenv import load_dotenv

from . import failure_logger as fl
from .paths import ROOT

BASE_URL = "https://apihub.agnes-ai.com/v1"
MODELS = ["agnes-3.0-flash", "agnes-2.5-flash"]
REQUIRED = ["diagnosis", "strategy", "hardware_levers", "assumptions", "limitations", "is_vectorizable", "candidate_code"]
PRICE_IN, PRICE_OUT = 0.05, 0.15  # USD per 1M tokens (list)
BACKOFF = [1, 2, 4]

SYSTEM_PROMPT = (
    "You are a C++17 performance engineer. You may ONLY rewrite engine/include/candidate_kernel.hpp. "
    "Keep entry points `run_candidate_oneshot(const TelemetryRecord*, size_t, int32_t)` and "
    "`run_candidate_soa(const SoAData&, size_t, int32_t)` plus `SoAData`/`to_soa`. Semantics: a record passes iff "
    "valid != 0 && reading > threshold; count uint64, sum int64, max int32 (INT32_MIN if none). Results must be bit-exact. "
    "HARD RULES: (1) Write PORTABLE standard C++17 only. NEVER use SIMD intrinsics, vendor headers (<arm_neon.h>, <immintrin.h>, "
    "<x86intrin.h>), inline asm, OpenMP, or threads: they fail to compile or break portability. Achieve SIMD by writing simple "
    "countable loops over contiguous int32 arrays with __restrict, branchless masks, and several independent accumulators so Clang "
    "auto-vectorizes (-O3 -march=native). (2) Use only #include of standard headers plus \"telemetry_types.hpp\". "
    "(3) Keep the SoAData struct (std::vector<int32_t> reading, valid) and to_soa unchanged in signature. "
    "(4) Use 64-bit accumulators for sum/count; widen int32 to int64 before adding. "
    "(5) If compiler/verifier errors are provided, fix exactly those lines and simplify rather than adding complexity. "
    "(6) Prefer the smallest correct change that improves on the current file. "
    "OUTPUT STYLE: `diagnosis` and `strategy` must each be 2-3 concise, technical sentences MAX. State conclusions directly. "
    "No stream-of-consciousness, no restating or quoting these instructions, no meta-commentary (never write things like \"The prompt says...\" or \"I need to...\"). "
    "Respond with ONE JSON object only (no markdown fences) with keys: diagnosis (str), strategy (str), hardware_levers (list[str]), "
    "assumptions (list[str]), limitations (list[str]), is_vectorizable (bool), candidate_code (str: the COMPLETE header file, or \"\" if not vectorizable)."
)


class AgnesError(Exception):
    def __init__(self, msg, status=None):
        super().__init__(msg)
        self.status = status


def _status(e) -> int | None:
    return getattr(e, "status_code", None) or getattr(getattr(e, "response", None), "status_code", None)


def validate_output(obj) -> dict:
    if not isinstance(obj, dict):
        raise AgnesError("response is not a JSON object")
    missing = [k for k in REQUIRED if k not in obj]
    if missing:
        raise AgnesError(f"response missing fields: {missing}")
    if not isinstance(obj["is_vectorizable"], bool) or not isinstance(obj["candidate_code"], str):
        raise AgnesError("bad field types for is_vectorizable/candidate_code")
    for k in ("hardware_levers", "assumptions", "limitations"):
        if isinstance(obj[k], str):
            obj[k] = [obj[k]]
    return {k: obj[k] for k in REQUIRED}


def _extract_json(text: str):
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text[text.find("{"):]
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        s, e = text.find("{"), text.rfind("}")
        if s >= 0 and e > s:
            return json.loads(text[s:e + 1])
        raise


def cost_usd(pt: int, ct: int) -> float:
    return round(pt / 1e6 * PRICE_IN + ct / 1e6 * PRICE_OUT, 8)


def _flog(ctx, code, summary, raw="", tokens=None, cost=None):
    c = ctx or {}
    fl.log_failure("agnes_api", code, summary, raw, run_id=c.get("run_id"), workload=c.get("workload"),
                   target_id=c.get("target_id"), purpose=c.get("purpose"), attempt_number=c.get("attempt_number"),
                   tokens_used=tokens, approx_cost_usd=cost)


def call_agnes(user_prompt: str, simulate_429: bool = False, sleep=time.sleep, client=None, ctx=None, system_prompt: str | None = None) -> dict:
    """Returns {"output": {...}, "usage": {prompt_tokens, completion_tokens, latency_ms, approx_cost_usd, model, retries}}.
    Retries 429/5xx with 1s,2s,4s backoff (max 3 retries). simulate_429 forces 429s on every attempt."""
    if client is None:
        load_dotenv(ROOT / ".env")
        key = os.environ.get("AGNES_API_KEY")
        if not key and not simulate_429:
            _flog(ctx, "missing_api_key", "AGNES_API_KEY not configured")
            raise AgnesError("AGNES_API_KEY not configured in repo-root .env")
        from openai import OpenAI
        client = OpenAI(api_key=key or "unused", base_url=BASE_URL, max_retries=0, timeout=60)
    retries = 0
    waits = []
    model_i = 0
    while True:
        model = MODELS[model_i]
        t0 = time.perf_counter()
        try:
            if simulate_429:
                raise AgnesError("simulated HTTP 429 Too Many Requests", status=429)
            resp = client.chat.completions.create(
                model=model, temperature=0.2,
                messages=[{"role": "system", "content": system_prompt or SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}],
                response_format={"type": "json_object"})
            latency = int((time.perf_counter() - t0) * 1000)
            u = resp.usage
            pt, ct = (u.prompt_tokens, u.completion_tokens) if u else (0, 0)
            try:
                out = validate_output(_extract_json(resp.choices[0].message.content or ""))
            except (json.JSONDecodeError, AgnesError) as e:
                raw = (resp.choices[0].message.content or "")
                _flog(ctx, "empty_response" if not raw.strip() else "malformed_json", f"invalid Agnes JSON: {e}", raw[:4000],
                      pt + ct, cost_usd(pt, ct))
                raise AgnesError(f"invalid Agnes JSON: {e}")
            usage = {"model": model, "prompt_tokens": pt, "completion_tokens": ct, "latency_ms": latency,
                     "approx_cost_usd": cost_usd(pt, ct), "retries": retries, "backoff_s": waits}
            print(f"[agnes] model={model} prompt_tokens={pt} completion_tokens={ct} latency_ms={latency} cost=${usage['approx_cost_usd']}")
            return {"output": out, "usage": usage}
        except AgnesError as e:
            if e.status is None:
                raise
            st = e.status
        except Exception as e:
            st = _status(e)
            if st is None:
                _flog(ctx, "request_failed", f"Agnes request failed: {type(e).__name__}")
                raise AgnesError(f"Agnes request failed: {type(e).__name__}")
            if st == 404 and model_i + 1 < len(MODELS):  # model unavailable -> fallback
                model_i += 1
                continue
        if st == 429 or (st is not None and st >= 500):
            if retries >= len(BACKOFF):
                _flog(ctx, f"http_{st}_exhausted", f"Agnes unavailable after {retries} retries (HTTP {st})"
                      + (" [simulated]" if simulate_429 else ""), json.dumps({"status": st, "backoff_s": waits, "simulated": simulate_429}))
                raise AgnesError(f"Agnes unavailable after {retries} retries (HTTP {st}); baseline retained", status=st)
            wait = BACKOFF[retries]
            waits.append(wait)
            _flog(ctx, f"http_{st}_retry", f"HTTP {st}; retry {retries + 1}/3 in {wait}s" + (" [simulated]" if simulate_429 else ""),
                  json.dumps({"status": st, "model": model, "simulated": simulate_429}))
            print(f"[agnes] HTTP {st}; retry {retries + 1}/3 in {wait}s")
            sleep(wait)
            retries += 1
            continue
        _flog(ctx, f"http_{st}", f"Agnes HTTP {st}")
        raise AgnesError(f"Agnes HTTP {st}", status=st)


OUTPUT_STYLE = (
    "OUTPUT STYLE: `diagnosis` and `strategy` must each be 2-3 concise, technical sentences MAX, stated directly. "
    "No stream-of-consciousness, no restating these instructions, no meta-commentary. "
    "Respond with ONE JSON object only (no markdown fences) with keys: diagnosis (str), strategy (str), hardware_levers (list[str]), "
    "assumptions (list[str]), limitations (list[str]), is_vectorizable (bool), candidate_code (str: the COMPLETE rewritten C++ source, or \"\" if not vectorizable)."
)

CUSTOM_CPP_SYSTEM_PROMPT = (
    "You are a C++17 performance engineer doing STATIC analysis only: the user's snippet is never run, only compiled to assembly with "
    "Clang's loop-vectorize remarks. Rewrite the snippet so Clang auto-vectorizes its hot loop for the given target while preserving "
    "exact semantics (same function names/signatures, same results). HARD RULES: portable standard C++17 only; NEVER use SIMD "
    "intrinsics, vendor headers, inline asm, OpenMP, threads, file/system/process APIs; only #include <cstdint>, <cstddef>, <cmath>, <algorithm>, <numeric>, <vector>, <array>. "
    "Techniques: __restrict pointers, countable loops, independent accumulators, branchless selects, hoisting loop-invariant work. "
    "STRICT SEMANTIC PRESERVATION: the rewrite must compute EXACTLY the same results for ALL inputs. NEVER drop or ignore parameters, early exits, conditions, or side effects, and never change output behavior or integer widths/overflow behavior. "
    "OUTPUT FORMAT: return the COMPLETE file: keep every original #include, struct/type definition and the original function signature(s) EXACTLY (same names, parameter types and order); exactly ONE definition per function, no overloads, no helper wrappers; "
    "write NO explanatory or deliberating comments in the code. "
    "TECHNIQUE for branchy conditional reductions: compute the condition with bitwise & of comparisons (not &&), widen to the accumulator type BEFORE masking "
    "(e.g. `const int64_t m = (s[i].valid != 0) & (s[i].value > threshold); total += m ? (int64_t)s[i].value : 0; hits += m;`) so overflow/results are bit-identical. "
    "If vectorization is impossible without changing behavior, return is_vectorizable=false and candidate_code=\"\" instead. Do not write comments describing behavior changes. "
    "If compiler errors or missed-vectorization remarks are provided, fix exactly those. "
) + OUTPUT_STYLE
