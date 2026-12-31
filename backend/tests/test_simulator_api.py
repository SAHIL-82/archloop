"""/api/simulator: static prediction endpoints. Submitted code is never executed."""
import shutil

import pytest
from fastapi.testclient import TestClient

from main import app
from routers import simulator
from services.paths import INCLUDE
from simulators.tests.test_phase1_m_series import needs_apple_sdk

client = TestClient(app)
needs_clang = pytest.mark.skipif(not shutil.which("clang++"), reason="clang++ not available")
M3 = "apple_m3_everest"
APPLE_M3 = pytest.param(M3, marks=needs_apple_sdk)

NAIVE = """#include <cstddef>
float f(const float* a, std::size_t n) {
    float s = 0;
    for (std::size_t i = 0; i < n; ++i) { s += a[i] * a[i]; __builtin_assume(i < n); }
    return s;
}
"""
SAXPY = """#include <cstddef>
void kernel(float* __restrict y, const float* __restrict x, float a, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) y[i] += a * x[i];
}
"""
BASELINE = (INCLUDE / "baseline_kernel.hpp").read_text()
CANDIDATE = (INCLUDE / "candidate_kernel.hpp").read_text()


@pytest.fixture(autouse=True)
def _no_local_calibration_report(tmp_path, monkeypatch):
    monkeypatch.setenv("ARCHLOOP_CALIBRATION_REPORT", str(tmp_path / "absent.json"))


def test_profiles_are_grouped_by_family():
    body = client.get("/api/simulator/profiles").json()
    families = {f["name"]: f["profiles"] for f in body["families"]}
    assert [p["id"] for p in families["Apple Silicon"]] == [
        "apple_m1_firestorm", "apple_m3_everest", "apple_m4_everest"]
    assert body["families"][0]["name"] == "Apple Silicon" and body["families"][-1]["name"] == "Reference"
    assert families["Reference"][0]["reference"] is True
    assert body["families"][1]["name"] == "Intel / AMD x86-64"
    assert [p["id"] for p in families["Intel / AMD x86-64"]] == [
        "amd_zen4", "amd_zen5", "intel_raptor_cove", "intel_skylake"]
    assert body["families"][2]["name"] == "Snapdragon X Elite"
    assert [p["id"] for p in families["Snapdragon X Elite"]] == ["oryon_x1e_80_100"]
    assert body["coming_soon"] == ["Mobile ARM"]
    m3 = families["Apple Silicon"][1]
    assert m3["isa"] == "aarch64" and m3["peak_ghz"] > m3["sustained_ghz"] and m3["calibration"] is None


@needs_clang
@needs_apple_sdk
def test_run_returns_the_pipeline_view():
    r = client.post("/api/simulator/run", json={"profile_id": M3, "cpp_code": SAXPY, "working_set_bytes": 4 << 20})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["bottleneck"] == "l2_bandwidth" and body["roofline"]["regime"] == "L2_BOUND"
    assert body["timeline"]["events"] and body["ports"] and body["entry"] is None
    sustained = client.post("/api/simulator/run", json={"profile_id": M3, "cpp_code": SAXPY, "mode": "sustained"})
    assert sustained.json()["clock_ghz"] < body["clock_ghz"]


@needs_clang
@needs_apple_sdk
def test_compare_returns_the_card():
    r = client.post("/api/simulator/compare", json={"profile_id": M3, "original_cpp": SAXPY, "optimized_cpp": SAXPY})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["speedup_range"] == [0.75, 1.3]  # +/-25%, rounded outwards
    assert body["directional_confidence"] == "WithinNoise" and body["direction"] == "same"
    assert body["cyclone_baseline_comparison"]["implied_speedup"] == 1.0
    assert body["calibration_summary"] is None and body["functional_status"] == "not_run"
    assert set(body["pipelines"]) == {"before", "after"}


@needs_clang
@needs_apple_sdk
@pytest.mark.parametrize("working_set", [None, 4 << 20])
def test_compare_runs_on_archloops_own_kernels(working_set):
    r = client.post("/api/simulator/compare", json={
        "profile_id": M3, "original_cpp": BASELINE, "optimized_cpp": CANDIDATE, "working_set_bytes": working_set})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["entry"] == {"original": "baseline_kernel", "optimized": "run_candidate_soa"}
    assert body["speedup_range"][0] < body["speedup_range"][1]


def test_prepare_exposes_only_the_timed_kernel():
    source, entry = simulator.prepare(CANDIDATE)
    assert entry == "run_candidate_soa" and "inline SoAData to_soa" in source
    assert "inline AggregateResult run_candidate_soa" not in source and "#pragma once" not in source
    assert "struct TelemetryRecord" in source and "telemetry_types.hpp" not in source


@pytest.mark.parametrize("code", [
    '#include "/etc/hosts"\nint f();',
    '/**/#include "/etc/hosts"\nint f();',
    '#/**/include "/etc/hosts"\nint f();',
    '#\\\ninclude "/etc/hosts"\nint f();',
    '%:include "/etc/hosts"\nint f();',
    '﻿#include "/etc/hosts"\nint f();',
    '\x00#include "/etc/hosts"\nint f();',
    'int f() { return system("true"); }',
    '#include <cstdio>\nint f();',
    '#include "telemetry_types.hpp"\n#include "../../.env"\ninline int baseline_kernel() { return 0; }',
    '#include "telemetry_types.hpp"\n/**/#include "/etc/hosts"\ninline int baseline_kernel() { return 0; }',
    '#include "telemetry_types.hpp"\nint unrelated() { return 0; }',
    "   ",
])
def test_unsafe_code_is_rejected_before_compiling(code, monkeypatch):
    def must_not_compile(*a, **k):
        raise AssertionError("screening let this through to the compiler")

    monkeypatch.setattr(simulator.sim, "simulate_kernel", must_not_compile)
    r = client.post("/api/simulator/run", json={"profile_id": M3, "cpp_code": code})
    assert r.status_code == 400, r.text
    assert "error" in r.json()


@pytest.mark.parametrize("change", [
    {"profile_id": "nope"}, {"profile_id": "llvm_cyclone_baseline"}, {"mode": "turbo"},
    {"working_set_bytes": 1}, {"working_set_bytes": 1 << 40}, {"work_per_iter": 0},
])
def test_bad_requests_are_400(change):
    r = client.post("/api/simulator/run", json={"profile_id": M3, "cpp_code": SAXPY, **change})
    assert r.status_code == 400, r.text


@needs_clang
def test_a_kernel_that_cannot_be_modelled_is_422():
    no_loop = "int f(int x) { return x + 1; }"
    r = client.post("/api/simulator/run", json={"profile_id": M3, "cpp_code": no_loop})
    assert r.status_code == 422 and "no loop" in r.json()["error"]
    broken = client.post("/api/simulator/run", json={"profile_id": M3, "cpp_code": "int f( {"})
    assert broken.status_code == 422 and "compile failed" in broken.json()["error"]


def test_existing_routes_are_still_registered():
    paths = set(app.openapi()["paths"])
    assert {"/api/system", "/api/baseline", "/api/optimize", "/api/custom_cpp", "/api/execute",
            "/api/history", "/api/failures"} <= paths


NESTED = """#include <cstddef>
void blur(float* __restrict out, const float* __restrict in, std::size_t rows, std::size_t cols) {
    for (std::size_t r = 1; r + 1 < rows; ++r)
        for (std::size_t c = 1; c + 1 < cols; ++c)
            out[r * cols + c] = 0.25f * (in[(r - 1) * cols + c] + in[(r + 1) * cols + c]
                                         + in[r * cols + c - 1] + in[r * cols + c + 1]);
}
"""
WITH_CALL = ("#include <cstddef>\n#include <cmath>\n"
             "void f(float* a, std::size_t n) { for (std::size_t i = 0; i < n; ++i) a[i] = std::sin(a[i]); }\n")


@needs_clang
@pytest.mark.parametrize("profile", [APPLE_M3, "amd_zen4", "intel_skylake", "oryon_x1e_80_100"])
def test_a_nested_kernel_is_modelled_and_disclosed_on_every_family(profile):
    r = client.post("/api/simulator/compare", json={
        "profile_id": profile, "original_cpp": NESTED, "optimized_cpp": NESTED, "working_set_bytes": 4 << 20})
    assert r.status_code == 200, r.text
    nested = [a for a in r.json()["approximations"] if a["code"] == "NESTED_LOOP"]
    assert nested and "outer-loop tiling order is approximated" in nested[0]["message"]


@needs_clang
@pytest.mark.parametrize("profile", [APPLE_M3, "amd_zen4", "oryon_x1e_80_100"])
def test_a_call_in_the_hot_loop_is_still_422(profile):
    r = client.post("/api/simulator/run", json={"profile_id": profile, "cpp_code": WITH_CALL})
    assert r.status_code == 422 and "cannot model this kernel" in r.json()["error"], r.text
