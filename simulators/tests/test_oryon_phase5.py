"""Oryon phase 5: public compare and simulate_kernel, regimes, hazard badges and the error budget."""
import json
from pathlib import Path

import jsonschema
import pytest

from simulators.engine import compare
from simulators.oryon import diagnostics, engine, runner
from simulators.profiles import loader
from simulators.tests.test_oryon_phase1 import needs_oryon_clang

SDX = "snapdragon-x-elite"
SCHEMA = json.loads((Path(__file__).parents[1] / "schemas" / "sim_trace.schema.json").read_text())

SCALAR_DOT = """
float dot(const float* a, const float* b, long n) {
    float s = 0;
#pragma clang loop vectorize(disable) interleave(disable) unroll(disable)
    for (long i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}
"""
VECTOR_DOT = """
float dot(const float* a, const float* b, long n) {
    float s = 0;
    for (long i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}
"""
SAXPY = "void f(float* __restrict y, const float* x, long n) { for (long i = 0; i < n; ++i) y[i] += 2.0f * x[i]; }"
AOS = """void f(const float* a, float* __restrict o, long n) {
    for (long i = 0; i < n; ++i) o[i] = a[4 * i] + a[4 * i + 1] * a[4 * i + 2] + a[4 * i + 3];
}"""
DIVIDE = "void f(const int* a, const int* b, int* __restrict o, long n) { for (long i = 0; i < n; ++i) o[i] = a[i] / b[i]; }"
ATOMIC = """void f(long* c, const long* x, long n) {
    for (long i = 0; i < n; ++i) __atomic_fetch_add(c, x[i], __ATOMIC_RELAXED);
}"""


def codes(source=None, working_set_bytes=None, **options):
    profile = loader.get_profile(SDX)
    result = engine.evaluate(source, working_set_bytes=working_set_bytes, **options)
    return {b["code"] for b in diagnostics.badges(result, profile, working_set_bytes)}


def asm(*body):
    return "\n".join(["f:", ".LBB0_1:", *("\t" + line for line in body), "\tsubs x9, x9, #1", "\tb.ne .LBB0_1",
                      "\tret"])


@pytest.fixture(scope="module")
def dots():
    return compare.compare(SCALAR_DOT, VECTOR_DOT, SDX, working_set_bytes=32 << 10)


# ---- routing and contract -------------------------------------------------------

@needs_oryon_clang
def test_compare_never_reaches_the_apple_engine(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("Snapdragon fell through to the M-series engine")

    monkeypatch.setattr(compare, "_evaluate", refuse)
    assert compare.compare(VECTOR_DOT, VECTOR_DOT, SDX)["oryon"]["regime"] == "l1_compute"
    assert compare.simulate_kernel(VECTOR_DOT, SDX)["oryon"]["clock_mode"] == "boost_1c"


def test_apple_profiles_are_not_rerouted():
    assert compare._oryon("apple_m3_everest") is None and compare._oryon("amd_zen4") is None


@needs_oryon_clang
def test_vectorized_kernel_is_predicted_faster(dots):
    card = dots["verification_card"]
    low, high = card["predicted_speedup_range"]
    assert dots["speedup"] > 2 and low <= dots["speedup"] <= high
    assert card["directional_confidence"] == "High"
    assert card["speedup_band_pct"] == 15 and card["cyclone_comparison"] is None and card["calibration"] is None
    assert card["work_per_iter"]["original"] < card["work_per_iter"]["optimized"]


@needs_oryon_clang
def test_trace_matches_the_schema(dots):
    jsonschema.validate(dots["trace"], SCHEMA)


@needs_oryon_clang
def test_pipeline_shows_three_port_groups_and_every_structure(dots):
    ports = dots["pipelines"]["after"]["ports"]
    assert [p["kind"] for p in ports] == ["int"] * 6 + ["lsu"] * 6 + ["fp_simd"] * 4
    assert any(p["pressure_pct"] > 0 for p in ports) and all(p["pressure_pct"] <= 100 for p in ports)
    s = dots["oryon"]["structures"]["after"]
    assert s["rob"]["entries"] == 680 and (s["ldq"]["entries"], s["stq"]["entries"]) == (192, 56)
    assert {r["name"]: r["entries"] for r in s["reservation_stations"]} == {"ixu": 120, "vxu": 192, "lsu": 64}
    held = [s["rob"], s["ldq"], s["stq"], *s["reservation_stations"]]
    assert all(0 <= x["peak"] <= x["entries"] for x in held) and s["rob"]["peak"] > 0


# ---- regimes ----------------------------------------------------------------

@needs_oryon_clang
def test_clock_modes_scale_time_but_not_cycles():
    fast = runner.simulate_kernel(VECTOR_DOT, SDX)
    slow = runner.simulate_kernel(VECTOR_DOT, SDX, clock_mode="sustained")
    assert (fast["clock_ghz"], slow["clock_ghz"]) == (4.0, 2.7)
    assert fast["cycles_per_element"] == slow["cycles_per_element"]
    ratio = slow["oryon"]["ns_per_iter"]["kernel"] / fast["oryon"]["ns_per_iter"]["kernel"]
    assert ratio == pytest.approx(4.0 / 2.7, rel=0.01)
    assert slow["oryon"]["regime"] == "multicore_sustained"


@needs_oryon_clang
def test_arm64ec_reports_its_register_ceiling():
    block = runner.simulate_kernel(VECTOR_DOT, SDX, abi="arm64ec")["oryon"]
    assert block["abi"] == "arm64ec" and block["abi_report"]["kernel"]["neon_registers_available"] == 16
    assert runner.simulate_kernel(VECTOR_DOT, SDX)["oryon"]["abi_report"] is None


@needs_oryon_clang
@pytest.mark.parametrize("size, regime, error", [
    (32 << 10, "l1_compute", [5, 15]), (4 << 20, "l2_tiled", [15, 20]), (16 << 20, "dram_irregular", [20, 30])])
def test_error_budget_follows_the_working_set(size, regime, error):
    block = runner.simulate_kernel(SAXPY, SDX, working_set_bytes=size)["oryon"]
    assert (block["regime"], block["error_budget"]["error_pct"]) == (regime, error)
    assert len(block["error_budget"]["bands"]) == 4
    text = " ".join(block["calibration_disclosure"])
    assert all(word in text for word in ("WriteAtomic", "SDOT", "SMMLA", "0x8154", "wperf"))


@needs_oryon_clang
def test_a_post_index_store_is_not_pointer_chasing():
    view = runner.simulate_kernel(SAXPY, SDX, working_set_bytes=32 << 10)
    assert view["oryon"]["disclosures"] == [] and view["oryon"]["regime"] == "l1_compute"


# ---- hazard badges --------------------------------------------------------------

@needs_oryon_clang
def test_structure_loads_are_flagged():
    badge = next(b for b in runner.simulate_kernel(AOS, SDX)["hazards"] if b["code"] == "LD34_UOP_EXPLOSION")
    assert "LD4" in badge["message"] and "uops" in badge["message"]


@needs_oryon_clang
def test_integer_division_is_flagged():
    assert "SDIV_VECTORIZATION_TRAP" in codes(DIVIDE)
    assert "SDIV_VECTORIZATION_TRAP" not in codes(VECTOR_DOT)


@needs_oryon_clang
def test_atomics_raise_the_coherence_cliff():
    view = runner.simulate_kernel(ATOMIC, SDX)
    badge = next(b for b in view["hazards"] if b["code"] == "CLUSTER_COHERENCE_CLIFF")
    assert all(tier in badge["message"] for tier in ("25–37 ns", "91–109 ns", "111–130 ns"))
    assert view["oryon"]["regime"] == "multicore_sustained"


@needs_oryon_clang
def test_large_pages_clear_the_dtlb_wall():
    assert "DTLB_896KB_WALL" in codes(SAXPY, 4 << 20)
    assert "DTLB_896KB_WALL" not in codes(SAXPY, 4 << 20, large_pages=True)
    assert "DTLB_896KB_WALL" not in codes(SAXPY, 256 << 10)


def test_zeroing_inside_the_loop_is_flagged():
    assert "ZERO_IDIOM_PORT_WASTE" in codes(asm="\n".join([asm("movi v0.2d, #0000000000000000",
                                                              "fadd v1.4s, v1.4s, v0.4s")]))
    assert "ZERO_IDIOM_PORT_WASTE" not in codes(asm=asm("movi v0.4s, #1", "fadd v1.4s, v1.4s, v0.4s"))


@pytest.mark.parametrize("body, addresses, code", [
    (["str x1, [x0]", "ldr x2, [x3]"], {0: [60], 1: [60]}, "STLF_64B_CLIFF"),
    (["strb w1, [x0]", "ldr x2, [x3]"], {0: [128], 1: [128]}, "STLF_NARROW_MERGE"),
])
def test_forwarding_failures_are_flagged(body, addresses, code):
    repeated = {index: values * 64 for index, values in addresses.items()}
    assert code in codes(asm=asm(*body), addresses=repeated)


@needs_oryon_clang
def test_aliased_streams_flag_the_way_stride():
    source = """void f(float* __restrict o, const float* a, const float* b, const float* c, const float* d,
                      const float* e, const float* g, long n) {
        for (long i = 0; i < n; ++i) o[i] = a[i] + b[i] + c[i] + d[i] + e[i] + g[i];
    }"""
    flagged = [b for b in runner.simulate_kernel(source, SDX, working_set_bytes=56 << 10, layout="aligned_16k")["hazards"]
               if b["code"] == "L1D_16KB_WAY_STRIDE"]
    assert flagged and flagged[0]["severity"] == "warning"
    staggered = runner.simulate_kernel(source, SDX, working_set_bytes=56 << 10)["hazards"]
    assert [b["severity"] for b in staggered if b["code"] == "L1D_16KB_WAY_STRIDE"] == ["info"]


@needs_oryon_clang
def test_compare_marks_which_side_has_each_hazard():
    result = compare.compare(DIVIDE, SAXPY, SDX)
    side = {a["kind"]: a["side"] for a in result["advisories"]}
    assert side["SDIV_VECTORIZATION_TRAP"] == "before"
    assert [h["code"] for h in result["optimized"]["hazards"]] == []
