"""Phase 5: blended load/store byte rates, the data-driven speedup range, clock modes."""
import json

import pytest

from simulators.calibration import report, run_calibration
from simulators.engine import analytical, model
from simulators.engine.compare import _significant, compare, confidence, predict, simulate_kernel, speedup_band
from simulators.frontend import aarch64_parser, compiler_driver
from simulators.profiles.loader import get_profile
from simulators.tests.test_phase1_m_series import needs_apple_sdk
from simulators.tests.test_phase2_m_series import FAST, NAIVE, validate_trace
from simulators.tests.test_phase4_calibration import FAKE, M3, SCALAR, apple_silicon

needs_clang = pytest.mark.skipif(not compiler_driver.find_clang(), reason="clang++ not available")

SAXPY = """#include <cstddef>
void kernel(float* __restrict y, const float* __restrict x, float a, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) y[i] += a * x[i];
}"""


class Access:
    def __init__(self, read=0, write=0):
        self.read_bytes, self.write_bytes = read, write


@pytest.mark.parametrize("read, write, cycles", [
    (128, 0, 128 / 48),   # read only: the 48-byte mode
    (0, 64, 2.0),         # write only: the 32-byte mode
    (64, 64, 2.0),        # balanced: the 32 + 32 mode
    (128, 64, 3.0),       # 2:1 mix: two cycles in three at 48 + 16
    (192, 16, 4.0),       # read heavy: the 48 + 16 mode alone
])
def test_byte_rate_modes_can_be_blended(read, write, cycles):
    mode = model.bandwidth_mode([Access(read), Access(write=write)], get_profile(M3))
    got = max(read / mode["read"], write / mode["write"] if write else 0)
    assert got == pytest.approx(cycles)


@needs_clang
@needs_apple_sdk
def test_saxpy_is_three_cycles_per_sixteen_elements():
    profile = get_profile(M3)
    compiled = compiler_driver.compile_kernel(SAXPY, profile)
    loop = aarch64_parser.hot_loop(aarch64_parser.parse_asm(compiled.asm, profile))
    assert analytical.analyze(loop, profile).cycles_per_iter == pytest.approx(3.0, abs=0.01)
    assert predict(SAXPY, M3)["sim_cycles_per_element"] == pytest.approx(3 / 16, rel=0.05)


# ---- speedup range ------------------------------------------------------------

def test_band_comes_from_the_measured_error():
    assert speedup_band(None)[0] == 0.25
    band, source = speedup_band({"mape_all_pct": 23.9, "kernels": 15})
    assert band == 0.25 and "15 measured kernels" in source
    assert speedup_band({"mape_all_pct": 40.0, "kernels": 15})[0] == 0.40
    assert speedup_band({"mape_all_pct": 40.1, "kernels": 15})[0] == 0.45
    assert speedup_band({"mape_all_pct": 400.0, "kernels": 15})[0] == 0.9
    assert speedup_band({"mape_all_pct": 0.0, "kernels": 15})[0] == 0.05


def test_verdict_depends_on_the_band():
    assert confidence(1.3, 0.25) == "Medium" and confidence(1.3, 0.15) == "High"
    assert confidence(1.4, 0.25) == "High" and confidence(0.7, 0.25) == "High"
    assert confidence(1.02, 0.25) == "WithinNoise"


@pytest.mark.parametrize("value, up, expected", [
    (1.25, True, 1.3), (0.75, False, 0.75), (30.0002, True, 30.0), (18.0001, False, 18.0),
    (2.44, False, 2.4), (2.41, True, 2.5), (0.0995, True, 0.1),
])
def test_range_ends_round_outwards(value, up, expected):
    assert _significant(value, up) == expected


@needs_clang
@needs_apple_sdk
def test_card_widens_with_a_worse_calibration(tmp_path, monkeypatch):
    plain = compare(NAIVE, FAST, M3)["verification_card"]
    assert plain["speedup_band_pct"] == 25 and "no hardware calibration" in plain["speedup_band_source"]
    path = tmp_path / "report.json"
    path.write_text(json.dumps({**FAKE, "metrics": {**FAKE["metrics"], "mape_all_pct": 41.0,
                                                    "cyclone_mape_l1_compute_pct": 80.0}}))
    monkeypatch.setenv(report.ENV_VAR, str(path))
    result = compare(NAIVE, FAST, M3)
    card = result["verification_card"]
    assert card["speedup_band_pct"] == 45 and card["calibration"]["cyclone_mape_l1_compute_pct"] == 80.0
    low, high = card["predicted_speedup_range"]
    assert low < plain["predicted_speedup_range"][0] and high > plain["predicted_speedup_range"][1]
    validate_trace(result["trace"])


# ---- clock modes and single-kernel view ------------------------------------------

@needs_clang
@needs_apple_sdk
def test_sustained_clock_changes_only_clock_dependent_results():
    in_core = [predict(SCALAR, M3, work=1, clock_mode=m)["cycles_per_element"] for m in ("peak", "sustained")]
    assert in_core[0] == in_core[1]
    peak, sustained = (predict(SAXPY, M3, working_set_bytes=64 << 20, clock_mode=m) for m in ("peak", "sustained"))
    # a slower clock moves more DRAM bytes per cycle
    assert sustained["cycles_per_element"] < peak["cycles_per_element"]
    assert sustained["roofline"]["attainable_gflops"] <= peak["roofline"]["attainable_gflops"] * 1.001
    assert get_profile(M3)["clock"]["peak_ghz"] == 4.056  # the registered profile is not modified
    with pytest.raises(ValueError):
        predict(SAXPY, M3, clock_mode="turbo")


@needs_clang
@needs_apple_sdk
def test_single_kernel_view():
    view = simulate_kernel(SAXPY, M3, working_set_bytes=32 << 10, max_events=50)
    assert view["bottleneck"] and view["cycles_per_element"] > 0
    assert len(view["timeline"]["events"]) == 50
    seqs = {i["seq"] for i in view["timeline"]["instructions"]}
    assert {e["seq"] for e in view["timeline"]["events"]} <= seqs
    assert {p["kind"] for p in view["ports"]} == {"int", "lsu", "fp_simd"}
    json.dumps(view)  # must be serialisable


# ---- re-scoring ------------------------------------------------------------

@apple_silicon
def test_repredict_keeps_the_measurements(tmp_path, monkeypatch, capsys):
    saved = {
        **FAKE, "peak_ghz": 4.056, "mode": "kpc", "fallback_reasons": [], "skipped_events": [],
        "host": {"brand": "Apple M3", "notes": []},
        "kernels": [{"name": "saxpy_l1", "measured": 0.2, "effective_ghz": 3.8, "spread_pct": 0.1,
                     "events_per_element": {"FIXED_CYCLES": 0.2}}],
    }
    path = tmp_path / "report.json"
    path.write_text(json.dumps(saved))
    monkeypatch.setenv(report.ENV_VAR, str(path))
    assert run_calibration.main(["--repredict"]) == 0
    new = json.loads(path.read_text())
    assert new["mode"] == "kpc" and new["generated"] == FAKE["generated"] and new["repredicted"]
    row = new["kernels"][0]
    assert row["measured"] == 0.2 and row["events_per_element"] == {"FIXED_CYCLES": 0.2}
    assert row["predicted"] == pytest.approx(3 / 16, rel=0.01)
