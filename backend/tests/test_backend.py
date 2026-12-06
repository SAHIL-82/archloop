import os

import pytest
from dotenv import load_dotenv
from fastapi.testclient import TestClient

from main import app
from services import agnes_client, clang_runner as cr, hw_probe, orchestrator as orch
from services.paths import ROOT

client = TestClient(app)
NATIVE = ["-O3", "-march=native"]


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
    mk = lambda o, b=1.5: {"ok": True, "median_ms": {"BM_Baseline_AoS": b, "BM_Candidate_OneShot": o, "BM_Candidate_KernelOnly": 0.2}}
    assert orch._slower(mk(0.9)) is None  # beats baseline, even if a prior hand-tuned kernel was faster
    assert orch._slower(mk(1.5))
    assert orch._slower(mk(2.0))
    assert orch._slower(None)
    assert orch._code_check("#include <arm_neon.h>") and "forbidden" in orch._code_check("#include <arm_neon.h>")


# ---------- failure log ----------
import json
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
