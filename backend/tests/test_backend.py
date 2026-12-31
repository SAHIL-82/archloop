import os
import platform

import pytest
from dotenv import load_dotenv
from fastapi.testclient import TestClient

from main import app
from services import agnes_client, clang_runner as cr, hw_probe, orchestrator as orch
from services.paths import ROOT

client = TestClient(app)
NATIVE = ["-O3", "-march=native"]


def needs_arm64(why):
    return pytest.mark.skipif(platform.machine() not in ("arm64", "aarch64"), reason=f"needs an ARM64 host: {why}")


NATIVE_X86 = "-march=native means x86-64 here, where Clang can vectorize the loop this test needs left scalar"


def test_hw_probe():
    h = hw_probe.probe()
    assert h["arch"] in ("arm64", "x86_64")
    assert h["os"] in ("Darwin", "Linux", "Windows")
    assert h["logical_cores"] >= h["physical_cores"] >= 1
    assert h["cache_line_bytes"] in (32, 64, 128, 256)
    assert h["simd"]


def test_parse_remarks_synthetic():
    txt = ("a.hpp:9:5: remark: vectorized loop (vectorization width: 4, interleaved count: 2) [-Rpass=loop-vectorize]\n"
           "a.hpp:9:5: remark: loop not vectorized [-Rpass-missed=loop-vectorize]\n"
           "b.hpp:8:5: remark: loop not vectorized: reason x [-Rpass-analysis=loop-vectorize]\n")
    r = cr.parse_remarks(txt)
    assert [x["kind"] for x in r] == ["vectorized", "missed", "analysis"]
    assert r[0]["file"] == "a.hpp" and r[0]["line"] == 9


@needs_arm64(NATIVE_X86)
def test_baseline_kernel_remarks():
    res = cr.check_remarks("baseline", NATIVE)
    assert res["ok"] and res["remarks"]
    assert all(r["file"] == "baseline_kernel.hpp" for r in res["remarks"])
    assert not res["vectorized"]  # conditional AoS reduction: cost model rejects it


def test_negative_control_remarks():
    res = cr.check_remarks("negative_control", NATIVE)
    assert res["ok"] and not res["vectorized"]
    kinds = {r["kind"] for r in res["remarks"]}
    assert "analysis" in kinds and "missed" in kinds


@needs_arm64("an x86-64 Clang rejects -march=armv8.2-a+simd unless given --target")
def test_cross_target_static_no_timing():
    res = cr.check_remarks("baseline", ["-O3", "-march=armv8.2-a+simd", "-S"], emit_asm=True)
    assert res["ok"] and "timing" not in res


@pytest.mark.parametrize("body", [
    {"target_id": "bogus", "purpose": "max_throughput", "workload": "telemetry_1m"},
    {"target_id": "apple_silicon", "purpose": "bogus", "workload": "telemetry_1m"},
    {"target_id": "apple_silicon", "purpose": "max_throughput", "workload": "bogus"},
    {"target_id": "apple_silicon"},
])
def test_optimize_invalid_400(body):
    r = client.post("/api/optimize", json=body)
    assert r.status_code == 400 and "error" in r.json()


def test_execute_invalid_400():
    assert client.post("/api/execute", json={"workload": "nope"}).status_code == 400


def test_baseline_invalid_400():
    assert client.post("/api/baseline", json={"target_id": "x", "workload": "telemetry_1m"}).status_code == 400


def test_system_endpoint():
    j = client.get("/api/system").json()
    assert set(j["targets"]) == {"apple_silicon", "intel_x86", "snapdragon_arm", "mobile_arm64"}
    assert len(j["purposes"]) == 3 and "baseline_kernel" in j["baseline_source"]


def test_mode_gating():
    p = orch.load_profiles()["targets"]
    mac = {"os": "Darwin", "arch": "arm64"}
    assert orch.mode_for(p["apple_silicon"], mac) == 1
    assert orch.mode_for(p["intel_x86"], mac) == 2
    assert orch.mode_for(p["mobile_arm64"], mac) == 2


def test_simulate_429_backoff_and_graceful_failure():
    sleeps = []
    with pytest.raises(agnes_client.AgnesError) as ei:
        agnes_client.call_agnes("x", simulate_429=True, sleep=sleeps.append)
    assert sleeps == [1, 2, 4] and ei.value.status == 429


def test_optimize_simulate_429_retains_baseline(monkeypatch):
    monkeypatch.setattr(agnes_client.time, "sleep", lambda s: None)
    monkeypatch.setattr(orch, "call_agnes", lambda p, simulate_429=False, ctx=None: agnes_client.call_agnes(p, simulate_429, sleep=lambda s: None, ctx=ctx))
    monkeypatch.setattr(orch, "append_history", lambda e: None)
    before = orch.CANDIDATE.read_text()
    r = client.post("/api/optimize", json={"target_id": "apple_silicon", "purpose": "max_throughput",
                                           "workload": "telemetry_1m", "simulate_429": True}).json()
    assert r["outcome"] == "agnes_unavailable_baseline_retained"
    assert orch.CANDIDATE.read_text() == before


def test_negative_control_retains_baseline(monkeypatch):
    monkeypatch.setattr(orch, "append_history", lambda e: None)
    r = client.post("/api/optimize", json={"target_id": "apple_silicon", "purpose": "max_throughput",
                                           "workload": "negative_control"}).json()
    assert r["outcome"] == "negative_control_retained_baseline" and r["detected_non_vectorizable"]
    assert r["candidate_modified"] is False


def test_system_has_negative_control_source():
    j = client.get("/api/system").json()
    assert "negative_control" in j["negative_control_source"] and "baseline_kernel" not in j["negative_control_source"]


def test_cost_formula():
    assert agnes_client.cost_usd(1_000_000, 1_000_000) == pytest.approx(0.20)


def test_live_agnes_smoke():
    load_dotenv(ROOT / ".env")
    if not os.environ.get("AGNES_API_KEY"):
        pytest.skip("AGNES_API_KEY not set")
    r = agnes_client.call_agnes("Smoke test: reply with the required JSON. Set is_vectorizable=false and candidate_code=\"\". "
                                "Fill other fields with one short string each.")
    assert set(r["output"]) == set(agnes_client.REQUIRED)
    u = r["usage"]
    assert u["model"] in agnes_client.MODELS and u["latency_ms"] > 0 and u["prompt_tokens"] > 0
    print(f"live ok model={u['model']} pt={u['prompt_tokens']} ct={u['completion_tokens']} ms={u['latency_ms']}")


def test_speed_gate():
    mk = lambda o, b=1.5, k=0.2: {"ok": True, "median_ms": {"BM_Baseline_AoS": b, "BM_Candidate_OneShot": o, "BM_Candidate_KernelOnly": k}}
    assert orch._slower(mk(0.9)) is None
    assert orch._slower(mk(1.35)) is None  # exactly 0.90x baseline passes
    assert "1.10x" in orch._slower(mk(1.40))  # ~7% faster: timing noise
    assert orch._slower(mk(1.5)) and orch._slower(mk(2.0))
    assert "kernel-only" in orch._slower(mk(0.9, k=1.6))  # kernel-only slower than baseline
    assert orch._slower(None)
    assert orch._code_check("#include <arm_neon.h>") and "forbidden" in orch._code_check("#include <arm_neon.h>")


# ---------- failure log ----------
import json
import os
from services import failure_logger as fl

STUB = (ROOT / "backend/config/candidate_stub.hpp").read_text()
USAGE = {"model": "m", "prompt_tokens": 100, "completion_tokens": 50, "latency_ms": 1, "approx_cost_usd": 0.00001, "retries": 0}
REQ = {"target_id": "apple_silicon", "purpose": "max_throughput", "workload": "telemetry_1m"}
MAC = {"os": "Darwin", "arch": "arm64", "logical_cores": 8, "physical_cores": 8, "cache_line_bytes": 128, "simd": "NEON 128-bit"}
FIELDS = {"timestamp_utc", "run_id", "stage", "workload", "target_id", "purpose", "attempt_number", "error_code",
          "summary", "raw_details", "tokens_used", "approx_cost_usd"}


def recs():
    return fl.read_failures()["failures"]


def fake_agnes(monkeypatch, code):
    out = {"diagnosis": "d", "strategy": "s", "hardware_levers": [], "assumptions": [], "limitations": [],
           "is_vectorizable": True, "candidate_code": code}
    monkeypatch.setattr(orch, "call_agnes", lambda p, simulate_429=False, ctx=None: {"output": out, "usage": USAGE})
    monkeypatch.setattr(orch, "MAX_ATTEMPTS", 1)


@pytest.fixture
def clean_candidate():
    yield
    orch.CANDIDATE.write_text(STUB)
    cr.native_build()


def test_log_schema_and_runtime_isolation(tmp_path):
    r = fl.log_failure("verifier", "x", "sum", "raw", run_id="r1", attempt_number=2, tokens_used=5, approx_cost_usd=0.1)
    assert set(r) == FIELDS and fl.path() == tmp_path / "failures.jsonl"
    assert fl.read_failures()["counts_by_stage"] == {"verifier": 1}


def test_log_invalid_input_logged():
    assert client.post("/api/optimize", json={**REQ, "target_id": "bogus"}).status_code == 400
    assert client.post("/api/optimize", json={"target_id": "apple_silicon"}).status_code == 400  # pydantic path
    r = recs()
    assert [x["stage"] for x in r] == ["input_validation"] * 2 and r[1]["target_id"] == "bogus"


def test_log_simulate_429(monkeypatch):
    monkeypatch.setattr(orch, "call_agnes", lambda p, simulate_429=False, ctx=None: agnes_client.call_agnes(p, simulate_429, sleep=lambda s: None, ctx=ctx))
    client.post("/api/optimize", json={**REQ, "simulate_429": True})
    codes = [x["error_code"] for x in reversed(recs())]
    assert codes == ["http_429_retry"] * 3 + ["http_429_exhausted"]
    assert all(x["stage"] == "agnes_api" and x["run_id"] and x["attempt_number"] == 1 for x in recs())


def test_log_intrinsics_rejection(monkeypatch, clean_candidate):
    fake_agnes(monkeypatch, '#include <arm_neon.h>\n' + STUB)
    r = client.post("/api/optimize", json=REQ).json()
    f = recs()[0]
    assert r["outcome"] == "failed_all_attempts_restored"
    assert f["stage"] == "intrinsics_gate" and f["tokens_used"] == 150 and f["approx_cost_usd"] == 0.00001


def test_log_empty_code(monkeypatch, clean_candidate):
    fake_agnes(monkeypatch, "   ")
    client.post("/api/optimize", json=REQ)
    assert recs()[0]["error_code"] == "empty_candidate_code"


def test_log_compile_failure(monkeypatch, clean_candidate):
    fake_agnes(monkeypatch, STUB + "\nthis is not c++")
    client.post("/api/optimize", json=REQ)
    f = recs()[0]
    assert f["stage"] == "candidate_compile" and "error" in f["raw_details"]


def test_log_verifier_failure(monkeypatch, clean_candidate):
    fake_agnes(monkeypatch, STUB.replace("> threshold", ">= threshold"))
    client.post("/api/optimize", json=REQ)
    f = recs()[0]
    raw = json.loads(f["raw_details"])
    assert f["stage"] == "verifier" and raw["failing_cases"]
    assert raw["failing_cases"][0] in f["summary"] and "dataset_threshold0_diff" in raw


def test_log_speed_gate(monkeypatch, clean_candidate):
    fake_agnes(monkeypatch, STUB)  # correct but naive
    monkeypatch.setattr(orch, "probe", lambda: MAC)
    bench = {"ok": True, "median_ms": {"BM_Baseline_AoS": 1.5, "BM_Candidate_OneShot": 1.6, "BM_Candidate_KernelOnly": 1.7}}
    monkeypatch.setattr(cr, "run_bench", lambda *a, **k: bench)
    client.post("/api/optimize", json=REQ)
    f = recs()[0]
    assert f["stage"] == "speed_gate" and "1.6" in f["summary"] and "1.5" in f["raw_details"]


def test_log_negative_control():
    client.post("/api/optimize", json={**REQ, "workload": "negative_control"})
    f = recs()[0]
    assert f["stage"] == "negative_control" and f["error_code"] == "non_vectorizable" and f["workload"] == "negative_control"


def test_log_execute_invalid_and_failure(monkeypatch):
    client.post("/api/execute", json={"workload": "nope"})
    assert recs()[0]["stage"] == "input_validation"
    monkeypatch.setattr(cr, "run_executor", lambda *a, **k: {"ok": False, "error": "boom"})
    client.post("/api/execute", json={"workload": "telemetry_1m"})
    assert {x["error_code"] for x in recs()} >= {"executor_failed"} and recs()[0]["stage"] == "execute"


def test_reject_logs_and_restores(clean_candidate):
    orch.CANDIDATE.write_text(STUB + "\n// tampered\n")
    r = client.post("/api/reject", json={"run_id": "abc", "reason": "not what I wanted"})
    assert r.status_code == 200 and r.json()["restored"]
    assert orch.CANDIDATE.read_text() == STUB
    f = recs()[0]
    assert f["stage"] == "human_reject" and f["summary"] == "not what I wanted" and f["run_id"] == "abc"


def test_failures_endpoint():
    fl.log_failure("verifier", "a", "s1")
    fl.log_failure("speed_gate", "b", "s2")
    j = client.get("/api/failures").json()
    assert j["total"] == 2 and j["failures"][0]["summary"] == "s2" and j["counts_by_stage"] == {"verifier": 1, "speed_gate": 1}
    d = client.get("/api/failures?format=download")
    assert "attachment" in d.headers["content-disposition"]


# ---------- custom C++ static mode ----------
from services import custom_cpp as cc

CREQ = {"target_id": "apple_silicon", "purpose": "max_throughput"}
VEC = ("#include <cstddef>\n#include <cstdint>\nint64_t f(const int32_t* __restrict a, const int32_t* __restrict b, std::size_t n)"
       "{int64_t s=0; for(std::size_t i=0;i<n;++i) s+=(int64_t)a[i]*b[i]; return s;}\n")


@pytest.mark.parametrize("bad", [
    "#include <fstream>\nint x;", "#include <cstdlib>\nint x;", "int f(){system(\"ls\");}", "int f(){popen(\"a\",\"r\");}",
    "int f(){fork();}", "int f(){execvp(0,0);}", "int f(){asm(\"nop\");}", "#include <filesystem>\n", '#include "/etc/passwd"\n',
    "#pragma omp parallel\n", "x" * 9000,
])
def test_custom_validation_blocks(bad):
    assert cc.validate(bad)
    r = client.post("/api/custom_cpp", json={**CREQ, "code": bad})
    assert r.status_code == 400 and recs()[0]["stage"] == "input_validation"


@needs_arm64(NATIVE_X86)
def test_custom_sample_and_compile_asm_only():
    assert cc.validate(cc.SAMPLE) is None
    flags = cc.target_flags(orch.load_profiles()["targets"]["apple_silicon"])
    r = cc.compile_to_asm(cc.SAMPLE, flags)
    assert r["ok"] and len(r["asm"]) > 0 and r["remarks"] and not r["vectorized"]
    assert cc.compile_to_asm(VEC, flags)["vectorized"]


def fake_custom(monkeypatch, codes):
    it = iter(codes)
    out = lambda c: {"diagnosis": "d", "strategy": "s", "hardware_levers": [], "assumptions": [], "limitations": [], "is_vectorizable": True, "candidate_code": c}
    use = {"prompt_tokens": 1, "completion_tokens": 1, "approx_cost_usd": 0.0}
    monkeypatch.setattr(cc, "call_agnes", lambda *a, **k: {"output": out(next(it)), "usage": use})


def test_custom_success_after_retry(monkeypatch):
    fake_custom(monkeypatch, ["this is not c++", VEC])
    r = client.post("/api/custom_cpp", json={**CREQ, "code": cc.SAMPLE}).json()
    assert r["outcome"] == "static_vectorized_unverified" and r["final_attempt"] == 2 and r["execution_disabled"]
    assert "Not Runtime-Tested" in r["badge"] and "Verified" not in r["badge"] and r["before_code"] == cc.SAMPLE and r["after_code"] == VEC
    assert r["after_remarks"] and [a["status"] for a in r["attempts"]] == ["compile_error", "vectorized"]
    assert recs()[0]["stage"] == "candidate_compile"


@needs_arm64(NATIVE_X86)
def test_custom_bounded_failure(monkeypatch):
    fake_custom(monkeypatch, [cc.SAMPLE] * 3)  # compiles but never vectorizes
    r = client.post("/api/custom_cpp", json={**CREQ, "code": cc.SAMPLE}).json()
    assert r["outcome"] == "failed_all_attempts" and len(r["attempts"]) == 3


def test_custom_rejects_unsafe_agnes_code(monkeypatch):
    fake_custom(monkeypatch, ['#include <cstdlib>\nint f(){return 0;}'] * 3)
    r = client.post("/api/custom_cpp", json={**CREQ, "code": cc.SAMPLE}).json()
    assert r["outcome"] == "failed_all_attempts" and recs()[0]["error_code"] == "unsafe_agnes_code"


@needs_arm64(NATIVE_X86)
def test_custom_sample_misses_then_branchless_vectorizes():
    flags = cc.target_flags(orch.load_profiles()["targets"]["apple_silicon"])
    b = cc.compile_to_asm(cc.SAMPLE, flags)
    assert b["ok"] and not b["vectorized"] and any(r["kind"] == "missed" for r in b["remarks"])
    good = cc.SAMPLE.replace("if (s[i].valid != 0 && s[i].value > threshold) {\n            total += s[i].value;\n            hits += 1;\n        }",
                             "const int64_t m = (s[i].valid != 0) & (s[i].value > threshold);\n        total += m ? (int64_t)s[i].value : 0;\n        hits += m;")
    assert good != cc.SAMPLE and cc.compile_to_asm(good, flags)["vectorized"]


def test_custom_semantic_drift_detected(monkeypatch):
    drop = ("#include <cstddef>\n#include <cstdint>\nstruct Sample { int32_t value; int32_t valid; };\n"
            "int64_t sum_above(const Sample* s, std::size_t n, int32_t threshold, int64_t* count)"
            "{int64_t t=0; for(std::size_t i=0;i<n;++i) t+=s[i].value; *count=(int64_t)n; return t;}\n")
    fake_custom(monkeypatch, [drop] * 3)
    r = client.post("/api/custom_cpp", json={**CREQ, "code": cc.SAMPLE}).json()
    assert r["outcome"] == "failed_all_attempts" and any("threshold" in x for x in r["semantic_drift_warning"])
    assert recs()[0]["error_code"] == "semantic_drift_warning"


def test_custom_drift_from_text():
    flags = ["-O3"]
    ok = cc.compile_to_asm(VEC, flags)
    assert cc.semantic_drift(ok, ok, VEC, {"strategy": "Remove the early exit to vectorize."})
    assert not cc.semantic_drift(ok, ok, VEC, {"strategy": "Branchless mask select."})


# ---------- static assembly evidence ----------
import stat
from services import asm_metrics as am

X86 = """\t.text
_f:
\txorl\t%eax, %eax
LBB0_1:                                 ## =>This Inner Loop Header: Depth=1
\tvpaddd\t(%rdi,%rax,4), %ymm0, %ymm0
\tvmovdqu\t%ymm0, (%rsi,%rax,4)
\taddq\t$8, %rax
\tcmpq\t%rdx, %rax
\tjne\tLBB0_1
\tcmpl\t$0, %ecx
\tje\tLBB0_3
\tjmp\tLBB0_3
LBB0_3:
\tretq
"""
ARM_LINUX = """f:
.LBB0_1:                                // =>This Inner Loop Header: Depth=1
\tldr\tq0, [x0], #16
\tadd\tv1.4s, v1.4s, v0.4s
\tsubs\tx1, x1, #4
\tb.ne\t.LBB0_1
\tcbz\tx2, .LBB0_2
.LBB0_2:
\tret
"""


def test_asm_metrics_x86_synthetic():
    m = am.compute(X86, [{"kind": "vectorized", "message": "vectorized loop (vectorization width: 8, interleaved count: 2)"}], "intel_x86", mca_path="")
    assert m["elements_per_iteration"] == 16
    assert m["hot_loop"] == {"instructions": 5, "conditional_branches": 1, "simd_ops": 2}
    assert m["function"]["conditional_branches"] == 2 and m["function"]["simd_ops"] == 2  # jmp is not conditional


def test_asm_metrics_arm_linux_syntax_and_immediates():
    m = am.compute(ARM_LINUX, [], "mobile_arm64", mca_path="")
    assert m["elements_per_iteration"] == 1
    assert m["hot_loop"] == {"instructions": 4, "conditional_branches": 1, "simd_ops": 2}  # '#16'/'#4' are immediates, not comments
    assert m["function"]["conditional_branches"] == 2


@needs_arm64(NATIVE_X86)
def test_asm_metrics_real_clang_before_after():
    flags = cc.target_flags(orch.load_profiles()["targets"]["apple_silicon"])
    b = am.compute(*(lambda r: (r["asm"], r["remarks"], "apple_silicon"))(cc.compile_to_asm(cc.SAMPLE, flags)), mca_path="")
    good = cc.SAMPLE.replace("if (s[i].valid != 0 && s[i].value > threshold) {\n            total += s[i].value;\n            hits += 1;\n        }",
                             "const int64_t m = (s[i].valid != 0) & (s[i].value > threshold);\n        total += m ? (int64_t)s[i].value : 0;\n        hits += m;")
    a = am.compute(*(lambda r: (r["asm"], r["remarks"], "apple_silicon"))(cc.compile_to_asm(good, flags)), mca_path="")
    assert b["hot_loop"]["simd_ops"] == 0 and a["hot_loop"]["simd_ops"] > 0
    assert a["hot_loop"]["conditional_branches"] < b["hot_loop"]["conditional_branches"]
    assert a["elements_per_iteration"] > b["elements_per_iteration"] == 1
    assert b["mca"] is None and a["mca"] is None


def _fake_mca(tmp_path, body, rc=0):
    p = tmp_path / "llvm-mca"
    p.write_text(f"#!/bin/sh\ncat <<'EOF'\n{body}\nEOF\nexit {rc}\n")
    p.chmod(p.stat().st_mode | stat.S_IEXEC)
    return str(p)


MCA_OUT = """Iterations:        100
Instructions:      400
Total Cycles:      104
Total uOps:        400

Dispatch Width:    6
uOps Per Cycle:    3.85
IPC:               3.85
Block RThroughput: 0.7"""


def test_mca_parsed_when_present(tmp_path):
    loop = am.loop_text(ARM_LINUX)
    assert "ldr q0" in loop and "//" not in loop
    r = am.run_mca(loop, "apple_silicon", mca_path=_fake_mca(tmp_path, MCA_OUT))
    assert r == {"total_cycles": 104.0, "ipc": 3.85, "block_rthroughput": 0.7, "iterations": 100, "cpu": "apple-m1"}


def test_mca_omitted_gracefully(tmp_path, monkeypatch):
    loop = am.loop_text(ARM_LINUX)
    assert am.run_mca(loop, "apple_silicon", mca_path=str(tmp_path / "nope")) is None
    assert am.run_mca(loop, "apple_silicon", mca_path=_fake_mca(tmp_path, "error: bad", rc=1)) is None
    assert am.run_mca(loop, "apple_silicon", mca_path=_fake_mca(tmp_path, "garbage")) is None
    assert am.run_mca(loop, "snapdragon_arm", mca_path=_fake_mca(tmp_path, MCA_OUT)) is None  # unmapped target
    monkeypatch.setattr(am, "find_mca", lambda: None)
    assert am.run_mca(loop, "apple_silicon") is None


def test_custom_endpoint_returns_asm_evidence_not_asm(monkeypatch):
    monkeypatch.setattr(am, "find_mca", lambda: None)
    fake_custom(monkeypatch, [VEC])
    r = client.post("/api/custom_cpp", json={**CREQ, "code": cc.SAMPLE}).json()
    assert r["before_asm_metrics"]["hot_loop"] and r["after_asm_metrics"]["hot_loop"]["simd_ops"] > 0
    assert r["before_asm_metrics"]["mca"] is None and "Mode 1" in r["asm_evidence_note"]
    assert "asm" not in r and "asm" not in r["after_asm_metrics"]


@needs_arm64("-march=native emits x86-64 code here, which the Apple llvm-mca model cannot read")
def test_real_llvm_mca_if_installed():
    if not am.find_mca():
        pytest.skip("llvm-mca not installed")
    flags = cc.target_flags(orch.load_profiles()["targets"]["apple_silicon"])
    r = cc.compile_to_asm(cc.SAMPLE, flags)
    m = am.compute(r["asm"], r["remarks"], "apple_silicon")["mca"]
    assert m and m["total_cycles"] > 0 and m["ipc"] > 0 and m["block_rthroughput"] > 0


# ---------- stale build + Mode 1 safety gate ----------
def test_no_stale_binary_on_back_to_back_rewrite(clean_candidate):
    broken = STUB.replace("> threshold", ">= threshold")
    cr.ensure_dataset("telemetry_1m")
    for _ in range(3):
        orch.CANDIDATE.write_text(STUB)
        assert cr.native_build(("verifier",))["ok"]
        assert cr.run_verifier()["ok"]
        built = next((cr.BUILD / "CMakeFiles" / "verifier.dir").rglob("*.o")).stat().st_mtime_ns
        orch.CANDIDATE.write_text(broken)
        os.utime(orch.CANDIDATE, ns=(built, built))  # rewrite lands in the same instant as the last build
        assert cr.native_build(("verifier",))["ok"]
        assert not cr.run_verifier()["ok"]


@pytest.mark.parametrize("snippet", [
    'inline void f() { system("id"); }', 'inline void f() { popen("id", "r"); }', "inline void f() { fork(); }",
    'inline void f() { execv("a", nullptr); }', "#include <fstream>", 'inline void f() { asm("nop"); }',
    "#include <sys/socket.h>", "inline void f() { socket(2, 1, 0); }",
    "int a = 1'0; const char* s = \"'/*\"; inline void f() { system(s); } //*/",
])
def test_safety_gate_rejects_before_write(monkeypatch, clean_candidate, snippet):
    orch.CANDIDATE.write_text(STUB)
    fake_agnes(monkeypatch, STUB + "\n" + snippet)
    client.post("/api/optimize", json=REQ)
    assert recs()[0]["stage"] == "safety_gate"
    assert orch.CANDIDATE.read_text() == STUB


def test_safety_gate_allows_stub_and_comments():
    from services.safety import check_kernel
    assert check_kernel(STUB) is None
    assert check_kernel(STUB + "\n// the system will connect and execute\n/* fork */") is None


# ---------- bug-hunt fixes ----------
def test_baseline_409_while_run_active():
    assert orch._lock.acquire(blocking=False)
    try:
        assert client.post("/api/baseline", json=REQ).status_code == 409
    finally:
        orch._lock.release()


def _drift(text):
    from services import custom_cpp as cc
    return cc.semantic_drift({"unused_params": []}, {"unused_params": []}, "", {"strategy": text})


@pytest.mark.parametrize("text", [
    "This changes the result for negative inputs.", "The early exit is removed.", "We drop the threshold check.",
    "The rewrite is not equivalent to the original.", "The loop no longer stops at the first match.",
    "This is not slower, but it alters the output.", "It does not allocate and changes the behavior.",
])
def test_semantic_drift_true_positive(text):
    assert _drift(text)


@pytest.mark.parametrize("text", [
    "Vectorizes the loop without changing the result.", "This does not alter the output.",
    "Rewritten while preserving exact semantics.", "There is no semantic change.",
    "It doesn't change the behavior.", "The output does not differ from the original.", "We never drop the threshold check.",
])
def test_semantic_drift_negated_assurance(text):
    assert not _drift(text)


def test_verifier_rejects_valid_equals_one(clean_candidate):
    wrong = STUB.replace("data[i].valid != 0u &&", "data[i].valid == 1u &&")
    assert wrong != STUB
    orch.CANDIDATE.write_text(wrong)
    assert cr.native_build(("verifier",))["ok"]
    assert cr.run_verifier()["report"]["cases"]["h_nonunit_valid"] == "fail"


@pytest.mark.parametrize("workload", ["telemetry_1m", "telemetry_3m", "telemetry_5m"])
def test_verifier_gets_selected_dataset(monkeypatch, clean_candidate, workload):
    seen = []
    monkeypatch.setattr(cr, "run_verifier", lambda ds=None: seen.append(ds.name) or {"ok": False, "report": None, "stderr": "", "stdout": ""})
    fake_agnes(monkeypatch, STUB)
    client.post("/api/optimize", json={**REQ, "workload": workload})
    assert seen == [f"{workload}.bin"]


@pytest.mark.parametrize("snippet", ["void f() { exit(0); }", 'extern "C" void _exit(int);', "void f() { abort(); }",
                                     'void f() { printf("x"); }', 'void f() { puts("x"); }', "#include <cstdio>", "#include <iostream>"])
def test_kernel_blocks_output_and_exit(snippet):
    from services.safety import check_kernel
    assert check_kernel(STUB + "\n" + snippet)
