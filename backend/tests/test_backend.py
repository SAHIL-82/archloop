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
    monkeypatch.setattr(orch, "call_agnes", lambda p, simulate_429=False: agnes_client.call_agnes(p, simulate_429, sleep=lambda s: None))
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
