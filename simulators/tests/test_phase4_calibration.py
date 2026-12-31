"""Phase 4: hardware calibration harness, metrics and the card's use of the report.

Nothing here needs root. Timing assertions are deliberately loose.
"""
import json
import math
import os
import platform

import pytest

from simulators.calibration import metrics, report, run_calibration
from simulators.calibration.kernels import KERNELS, get_kernel
from simulators.engine.compare import compare
from simulators.tests.test_phase2_m_series import validate_trace
from simulators.profiles.loader import get_profile

apple_silicon = pytest.mark.skipif(platform.system() != "Darwin" or platform.machine() != "arm64",
                                   reason="needs an Apple Silicon Mac")
CPU = run_calibration.detect_host()["brand"] if platform.system() == "Darwin" else ""
steady_clock = pytest.mark.skipif("Virtual" in CPU, reason=f"needs a physical Apple Silicon Mac: {CPU} shares its "
                                                           "host, so timings vary by more than this test allows")
M3 = "apple_m3_everest"


@pytest.fixture(scope="module")
def harness(tmp_path_factory):
    profile = get_profile(run_calibration.detect_host()["profile"])
    return run_calibration.Harness(profile, tmp_path_factory.mktemp("calibration"))  # -Wall -Wextra -Werror


@pytest.fixture(scope="module")
def dot_timings(harness):
    return {name: harness.measure(harness.build(get_kernel(name)), "wallclock", trials=7)
            for name in ("dot_k4_l1", "dot_k8_l1")}


# ---- harness -------------------------------------------------------------

@apple_silicon
@steady_clock
def test_wallclock_timings_are_positive_and_k8_is_not_slower(dot_timings):
    for timing in dot_timings.values():
        assert timing["mode"] == "wallclock" and timing["fallback_reason"] is None
        assert timing["cycles_per_element"] > 0 and timing["ns_per_element"] > 0
        assert 1.0 < timing["effective_ghz"] < 6.0
        assert timing["elements_per_call"] == 4096
    k4, k8 = (dot_timings[n]["cycles_per_element"] for n in ("dot_k4_l1", "dot_k8_l1"))
    assert k8 <= k4 * 1.10


@apple_silicon
@steady_clock
def test_dependent_add_chain_measures_one_cycle_per_op(harness):
    """Checks the wall-clock cycle conversion against a loop whose cost is known."""
    timing = harness.measure(harness.build(get_kernel("scalar_int_chain")), "wallclock", trials=7)
    assert timing["cycles_per_element"] == pytest.approx(1.0, rel=0.15)


@apple_silicon
@pytest.mark.skipif(os.geteuid() == 0, reason="checks the unprivileged fallback")
def test_kpc_mode_without_root_falls_back_to_wallclock(harness):
    timing = harness.measure(harness.build(get_kernel("dot_k4_l1")), "kpc", trials=3)
    assert timing["requested_mode"] == "kpc" and timing["mode"] == "wallclock"
    assert timing["fallback_reason"] and timing["cycles_per_element"] > 0
    assert timing["events_per_element"] == {}


# ---- host mapping -------------------------------------------------------------

@pytest.mark.parametrize("brand, family, profile, noted", [
    ("Apple M1", 0x1B588BB3, "apple_m1_firestorm", False),
    ("Apple M2", 0xDA33D83D, "apple_m1_firestorm", True),
    ("Apple M3", 0xFA33415E, M3, False),
    ("Apple M3 Max", 0x72015832, M3, True),
    ("Apple M4", 0x6F5129AC, "apple_m4_everest", False),
    ("Apple M9", 0x12345678, "apple_m4_everest", True),
    ("Apple processor", -97304226, M3, False),   # brand unknown: signed hw.cpufamily decides
])
def test_host_mapping(brand, family, profile, noted):
    host = run_calibration.detect_host(brand, family)
    assert host["profile"] == profile and bool(host["notes"]) == noted


# ---- metrics -------------------------------------------------------------

def test_mape_and_kendall_tau():
    assert metrics.mape([(1.1, 1.0), (1.5, 2.0)]) == pytest.approx(17.5)
    assert metrics.mape([]) is None
    assert metrics.kendall_tau([1, 2, 3, 4], [10, 20, 30, 40]) == 1.0
    assert metrics.kendall_tau([1, 2, 3, 4], [4, 3, 2, 1]) == -1.0
    # one tie in x: 5 concordant, 0 discordant -> 5 / sqrt(5 * 6)
    assert metrics.kendall_tau([1, 1, 2, 3], [1, 2, 3, 4]) == pytest.approx(5 / math.sqrt(30))
    assert metrics.kendall_tau([1, 1], [1, 2]) is None


def row(name, predicted, measured, group="l1_compute", pair=None):
    return {"name": name, "group": group, "pair": pair, "predicted": predicted, "simulated": predicted,
            "cyclone": 2 * measured, "measured": measured}


def test_summary_and_directional_agreement():
    rows = [
        row("a", 2.0, 2.0, pair=("p", "baseline")), row("b", 1.0, 1.0, pair=("p", "optimized")),
        row("c", 2.0, 1.0, "memory", ("q", "baseline")), row("d", 1.0, 1.0, "memory", ("q", "optimized")),
        row("dot_k8_l1", 0.17, 0.17), row("dot_k8_l2", 0.25, 0.50, "memory"),
    ]
    m = metrics.summarize(rows)
    assert m["mape_l1_compute_pct"] == pytest.approx(0)
    assert m["mape_all_pct"] == pytest.approx((100 + 50) / 6)
    assert m["cyclone_mape_l1_compute_pct"] == pytest.approx(100)
    assert (m["directional_correct"], m["directional_pairs"]) == (1, 2)
    assert m["pairs"]["q"]["predicted"] == "faster" and m["pairs"]["q"]["measured"] == "same"
    assert m["l2_bandwidth"]["achieved_bytes_per_cycle"] == pytest.approx(16)
    assert m["l2_bandwidth"]["update_suggested"]


def test_l2_hint_is_only_a_lower_bound_when_l1_limited():
    hint = metrics.l2_hint(measured_cpe=0.17, l1_cpe=0.17)
    assert hint["l1_limited"] and "at least" in hint["advice"]
    assert metrics.l2_hint(measured_cpe=0.26)["update_suggested"] is False


@apple_silicon
def test_metrics_on_real_wallclock_timings(dot_timings):
    rows = []
    for name, timing in dot_timings.items():
        kernel = get_kernel(name)
        predicted = run_calibration.predict(kernel, run_calibration.detect_host()["profile"])
        rows.append(run_calibration.make_row(kernel, predicted, timing, 4.056))
    m = metrics.summarize(rows)
    assert 0 <= m["mape_l1_compute_pct"] < 100
    assert m["directional_pairs"] == 1 and rows[0]["measured_gflops"] > 1


# ---- kernels -------------------------------------------------------------

def test_the_suite_has_the_requested_kernels_and_pairs():
    assert len({k.name for k in KERNELS}) == len(KERNELS) == 15
    pairs = [k.pair for k in KERNELS if k.pair]
    assert sorted(pairs) == sorted((key, role) for key in ("dot", "four_pass", "gemm", "scalar_int")
                                   for role in ("baseline", "optimized"))


@apple_silicon
@pytest.mark.parametrize("kernel", KERNELS, ids=lambda k: k.name)
def test_every_kernel_builds_and_is_predicted(harness, kernel):
    assert harness.build(kernel).exists()
    predicted = run_calibration.predict(kernel, M3)
    assert predicted["cycles_per_element"] > 0 and predicted["cyclone_cycles_per_element"] > 0
    assert (predicted["sim_cycles_per_element"] is None) == bool(kernel.trace_driver)


# ---- the Verification Card ---------------------------------------------------

SCALAR = """float kernel(const float* a, int n) {
    float s = 0;
    #pragma clang loop vectorize(disable) unroll(disable)
    for (int i = 0; i < n; ++i) s += a[i];
    return s;
}"""

FAKE = {
    "generated": "2026-12-10T12:00:00+00:00", "profile": M3, "mode": "kpc", "host": {"brand": "Apple M3"},
    "metrics": {"kernels": 15, "mape_l1_compute_pct": 12.4, "mape_all_pct": 18.6, "kendall_tau": 0.91,
                "directional_correct": 4, "directional_pairs": 4},
}


def card(profile="apple-m3"):
    result = compare(SCALAR, SCALAR, profile, work_per_iter=(1, 1))
    return result["verification_card"], result


def test_card_without_a_report():
    got, _ = card()
    assert got["calibration"] is None and "Not measured on hardware" in got["calibration_note"]


def test_card_reads_a_matching_report(tmp_path, monkeypatch):
    path = tmp_path / "report.json"
    path.write_text(json.dumps(FAKE))
    monkeypatch.setenv(report.ENV_VAR, str(path))
    got, result = card()
    note = got["calibration_note"]
    assert "MAPE 12% on L1 compute" in note and "tau 0.91" in note and "4/4" in note
    assert "These kernels were not timed" in note and got["calibration"]["mode"] == "kpc"
    validate_trace(result["trace"])
    other, _ = card("apple-m4")  # a report for M3 says nothing about M4
    assert other["calibration"] is None and "Not measured on hardware" in other["calibration_note"]


@pytest.mark.parametrize("content", ["not json", "[]", "{}", json.dumps({**FAKE, "metrics": {"kernels": 1}}),
                                     json.dumps({**FAKE, "metrics": {**FAKE["metrics"], "kendall_tau": None}})])
def test_card_ignores_a_broken_report(tmp_path, monkeypatch, content):
    path = tmp_path / "report.json"
    path.write_text(content)
    monkeypatch.setenv(report.ENV_VAR, str(path))
    got, _ = card()
    assert got["calibration"] is None and "Not measured on hardware" in got["calibration_note"]


def test_a_subset_run_does_not_overwrite_the_report(tmp_path, monkeypatch, capsys):
    path = tmp_path / "report.json"
    monkeypatch.setenv(report.ENV_VAR, str(path))
    monkeypatch.setattr(run_calibration, "calibrate", lambda *a, **k: None)
    monkeypatch.setattr(run_calibration, "markdown", lambda result: "table")
    assert run_calibration.main(["--kernels=dot_k4_l1"]) == 0
    assert not path.exists()
