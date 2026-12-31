"""/api/simulator for Snapdragon X Elite. Submitted code is never executed."""
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from main import app
from simulators.tests.test_phase1_m_series import needs_apple_sdk

client = TestClient(app)
needs_clang = pytest.mark.skipif(not shutil.which("clang++"), reason="clang++ not available")
SDX = "snapdragon-x-elite"
M3 = "apple_m3_everest"

SERIAL = """#include <cstddef>
float f(const float* a, const float* b, std::size_t n) {
    float s = 0;
    for (std::size_t i = 0; i < n; ++i) s = s * a[i] + b[i];  // a recurrence: it cannot be vectorized
    return s;
}
"""
VECTOR = """#include <cstddef>
float f(const float* a, const float* b, std::size_t n) {
    float s = 0;
    for (std::size_t i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}
"""
SAXPY = """#include <cstddef>
void kernel(float* __restrict y, const float* __restrict x, float a, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) y[i] += a * x[i];
}
"""


def post(endpoint, **body):
    response = client.post(f"/api/simulator/{endpoint}", json=body)
    return response.status_code, response.json()


def run(**body):
    status, out = post("run", **{"profile_id": SDX, "cpp_code": SAXPY, **body})
    assert status == 200, out
    return out


@pytest.mark.parametrize("name", [SDX, "oryon_x1e_80_100", "oryon-1"])
@needs_clang
def test_every_name_is_accepted(name):
    body = run(profile_id=name)
    assert body["profile"] == "oryon_x1e_80_100" and body["family"] == "snapdragon"


@needs_clang
def test_run_returns_the_oryon_view():
    body = run(working_set_bytes=32 << 10)
    assert body["calibration_badge"] == "Model Estimate — Unvalidated" and body["arch"] == "aarch64"
    assert len(body["ports"]) == 16 and body["timeline"]["events"] and body["entry"] is None
    assert body["oryon"]["structures"]["kernel"]["rob"]["entries"] == 680
    assert body["advisories"] == [] and body["hazards"] == []


@needs_clang
def test_compare_returns_the_card_budget_and_trace():
    status, body = post("compare", profile_id=SDX, original_cpp=SERIAL, optimized_cpp=VECTOR,
                        working_set_bytes=32 << 10, include_trace=True)
    assert status == 200, body
    assert body["direction"] == "faster" and body["directional_confidence"] == "High"
    assert body["speedup_range"][0] > 1 and body["speedup_band_pct"] == 15
    assert body["cyclone_baseline_comparison"] is None and body["calibration_summary"] is None
    assert body["oryon"]["error_budget"]["regime"] == "l1_compute"
    assert set(body["pipelines"]) == {"before", "after"} and set(body["hazards"]) == {"before", "after"}
    assert body["trace"]["header"]["profile"] == "oryon_x1e_80_100" and body["functional_status"] == "not_run"


@needs_clang
def test_regime_toggles_change_the_result():
    boost = run(working_set_bytes=4 << 20)
    assert (boost["oryon"]["clock_mode"], boost["oryon"]["page_size_kib"]) == ("boost_1c", 4)
    assert run(mode="sustained")["clock_ghz"] == 2.7
    assert run(clock_mode="all_core_peak")["clock_ghz"] == 3.4
    large = run(working_set_bytes=4 << 20, large_pages=True)
    assert large["oryon"]["page_size_kib"] == 2048
    assert "DTLB_896KB_WALL" in [h["code"] for h in boost["hazards"]]
    assert "DTLB_896KB_WALL" not in [h["code"] for h in large["hazards"]]
    assert run(abi="arm64ec")["oryon"]["abi_report"]["kernel"]["gprs_available"] == 25
    assert run(working_set_bytes=32 << 10, layout="aligned_16k")["oryon"]["layout"] == "aligned_16k"


@pytest.mark.parametrize("field", [{"clock_mode": "turbo"}, {"abi": "x86"}, {"layout": "random"}])
def test_bad_settings_are_rejected(field):
    status, body = post("run", profile_id=SDX, cpp_code=SAXPY, **field)
    assert status == 400 and next(iter(field)) in body["error"]


@pytest.mark.parametrize("profile", [M3, "amd_zen4"])
@pytest.mark.parametrize("field", [{"clock_mode": "boost_1c"}, {"abi": "arm64ec"}, {"large_pages": True},
                                   {"layout": "aligned_16k"}])
def test_other_processors_refuse_snapdragon_settings(profile, field):
    status, body = post("run", profile_id=profile, cpp_code=SAXPY, **field)
    assert status == 400 and "only Snapdragon" in body["error"]


@needs_clang
@needs_apple_sdk
def test_apple_responses_carry_nothing_new():
    status, body = post("compare", profile_id=M3, original_cpp=SERIAL, optimized_cpp=VECTOR)
    assert status == 200, body
    assert not {"oryon", "family", "arch", "advisories", "hazards", "calibration_badge"} & set(body)


@needs_clang
@pytest.mark.parametrize("profile", [SDX, pytest.param(M3, marks=needs_apple_sdk),
                                     pytest.param("apple_m4_everest", marks=needs_apple_sdk)])
def test_the_benchmark_kernel_pair_is_modelled(profile):
    root = Path(__file__).resolve().parents[2]
    status, body = post("compare", profile_id=profile,
                        original_cpp=(root / "engine/include/baseline_kernel.hpp").read_text(),
                        optimized_cpp=(root / "backend/config/candidate_stub.hpp").read_text())
    assert status == 200, body
    assert body["speedup_range"]
