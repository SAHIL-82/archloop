import json
import platform
import random
from pathlib import Path

import pytest

from simulators.engine import analytical, ooo_sim, spu_adapter, trace_gen
from simulators.engine.compare import compare
from simulators.engine.memory import CacheHierarchyOracle, CacheModel
from simulators.engine.model import build_uops
from simulators.frontend import compiler_driver as driver
from simulators.profiles import loader
from simulators.tests.test_phase1_m_series import needs_apple_sdk
from simulators.tests.test_phase2_m_series import DOT_K8, FAST, M1, M4, NAIVE, loop_of, validate_trace

KIB, MIB = 1 << 10, 1 << 20
needs_clang = pytest.mark.skipif(not driver.find_clang(), reason="clang++ not available")
needs_native = pytest.mark.skipif(
    platform.system() != "Darwin" or platform.machine() != "arm64" or not driver.find_clang(),
    reason="native tracing needs arm64 macOS")


def m4():
    return loader.get_profile(M4)


def run(loop, profile, trace):
    oracle = CacheHierarchyOracle(profile, trace)
    steady = analytical.analyze(loop, profile, memory=oracle.stats, trace=trace)
    return oracle.stats, steady, ooo_sim.simulate(loop, profile, oracle=oracle)


# ---- working-set ladder -----------------------------------------------------

@pytest.mark.parametrize("size,per_16,binding,regime,gflops", [
    (32 * KIB, 8 / 3, "load_ports", "L1_BOUND", 54.1),
    (4 * MIB, 4.0, "l2_bandwidth", "L2_BOUND", 36.1),
    (64 * MIB, 5.66, "dram_bandwidth", "DRAM_BW_BOUND", 25.5),
])
def test_working_set_ladder(size, per_16, binding, regime, gflops):
    profile = m4()
    stats, steady, sim = run(DOT_K8, profile, trace_gen.symbolic_trace(DOT_K8, profile, size))
    assert steady.cycles_per_iter / 2 == pytest.approx(per_16, rel=0.05)  # 32 elements per iteration
    assert sim.cycles_per_iter == pytest.approx(steady.cycles_per_iter, rel=0.10)
    assert steady.binding_bottleneck == binding
    assert steady.roofline["regime"] == regime
    assert steady.roofline["attainable_gflops"] == pytest.approx(gflops, rel=0.05)

    traffic = stats.traffic
    if size == 32 * KIB:
        assert traffic.l1_hit_rate > 0.98 and traffic.dtlb_misses == 0
    elif size == 4 * MIB:  # past the 2.5 MiB L1 DTLB reach, inside L2
        assert traffic.line_hits["L2"] > 0 and traffic.dram_bytes == 0
        assert traffic.dtlb_misses > 0 and traffic.page_walks == 0
        assert any(e["kind"] == "stall" and e["reason"] == "L1_DTLB_MISS" for e in sim.events)
    else:
        assert traffic.line_hits["DRAM"] > 0 and traffic.slc_bytes == 0
        assert steady.roofline["dram_gb_per_s"] == pytest.approx(102.0, rel=0.02)
        assert steady.roofline["arithmetic_intensity"] == pytest.approx(0.25)
        assert any(e["kind"] == "stall" and e["reason"] == "DRAM_MISS" for e in sim.events)
        trace = sim.trace()
        validate_trace(trace)
        assert spu_adapter.to_spu_trace(trace)


def test_random_pointer_chase_hits_the_latency_wall():
    profile, chase = m4(), loop_of("ldr x0, [x0]")
    _, steady, sim = run(chase, profile, trace_gen.symbolic_trace(chase, profile, 48 * MIB))
    assert steady.roofline["regime"] == "DRAM_LATENCY_BOUND"
    # DRAM is 451 cycles. The average is lower: L2 + SLC hold half of 48 MiB, helped by 128 B fills.
    assert 0.6 * 451 < steady.cycles_per_iter < 451
    assert sim.cycles_per_iter == pytest.approx(steady.cycles_per_iter, rel=0.10)


# ---- caches and TLB ---------------------------------------------------------

def test_l1_is_8_way_lru():
    cache = CacheModel(m4())
    same_set = [n * 16 * KIB for n in range(9)]  # 256 sets x 64 B apart
    for address in same_set[:8]:
        cache.access(0, address, 8, False)
    assert cache.access(0, same_set[0], 8, False)[0] == "L1"  # now most recent
    cache.access(0, same_set[8], 8, False)
    assert cache.access(0, same_set[0], 8, False)[0] == "L1"
    assert cache.access(0, same_set[1], 8, False)[0] == "L2"  # the least recently used line was evicted


def test_slc_is_an_exclusive_victim_cache():
    cache = CacheModel(m4())
    order = random.Random(1)
    for n in range(180_000):  # 22 MiB: more than L2, less than L2 + SLC
        cache.access(0, n * 128, 8, False)
    assert any(cache.slc.sets) and cache.traffic.slc_bytes == 0  # filled by evictions only
    for _ in range(20_000):
        cache.access(0, order.randrange(180_000) * 128, 8, False)
    assert cache.traffic.slc_bytes > 0
    l2 = {line for entries in cache.l2.sets for line in entries}
    slc = {line for entries in cache.slc.sets for line in entries}
    assert l2 and slc and not l2 & slc


@pytest.mark.parametrize("pages,cycles", [(100, 3.0), (200, 9.0)])
def test_one_line_per_page_chase_pays_for_dtlb_misses(pages, cycles):
    profile, chase = m4(), loop_of("ldr x0, [x0]")
    uops = build_uops(chase.instructions, profile)
    addresses = [n * (16 * KIB + 64) for n in range(pages)]  # data stays in L1
    stats, steady, sim = run(chase, profile, trace_gen.list_trace(uops, {uops[0].index: addresses}))
    assert stats.traffic.l1_hit_rate == 1.0
    assert steady.cycles_per_iter == pytest.approx(cycles, rel=0.01)
    assert sim.cycles_per_iter == pytest.approx(cycles, rel=0.05)


# ---- LSU mechanics ------------------------------------------------------------

@pytest.mark.parametrize("line,cycles", [
    ("ldr x0, [x0]", 3),
    ("ldr x0, [x0, #16]", 3),
    ("ldp x0, x2, [x0]", 3),
    ("ldp x2, x0, [x0]", 4),  # second register
    ("ldr x0, [x1, x0, lsl #3]", 4),  # indexed
])
def test_load_to_use_latency(line, cycles):
    assert analytical.analyze(loop_of(line), loader.get_profile(M1)).cycles_per_iter == pytest.approx(cycles)


@pytest.mark.parametrize("body,cycles", [
    (["str x2, [x1]", "ldr x2, [x1]"], 6),
    (["str x2, [x1, #60]", "ldr x2, [x1, #60]"], 7),
    (["str w2, [x1]", "str w2, [x1, #4]", "ldr x2, [x1]"], 7),
    (["strh w2, [x1]", "strh w2, [x1, #2]", "strh w2, [x1, #4]", "strh w2, [x1, #6]", "ldr x2, [x1]"], 8),
    ([*[f"strb w2, [x1, #{n}]" for n in range(8)], "ldr x2, [x1]"], 10),
    (["str w2, [x1, #60]", "str w2, [x1, #64]", "ldr x2, [x1, #60]"], 27),
])
def test_store_to_load_forwarding(body, cycles):
    profile, loop = loader.get_profile(M1), loop_of(*body)
    trace = trace_gen.symbolic_trace(loop, profile, 4 * KIB)
    assert analytical.analyze(loop, profile, trace=trace).cycles_per_iter == pytest.approx(cycles)
    sim = ooo_sim.simulate(loop, profile, trace=trace)
    # Only 2 stores issue per cycle, so the last of n stores starts late; the bound ignores that.
    late = (sum(line.startswith("st") for line in body) - 1) // 2
    assert sim.cycles_per_iter == pytest.approx(cycles + late, rel=0.05)
    assert ("STLF_64B_FAIL" in sim.stalls) == (cycles == 27)


def test_page_and_line_crossing_penalties():
    profile, loop = m4(), loop_of("ldr q0, [x1]")
    uops = build_uops(loop.instructions, profile)

    def penalty(address):
        oracle = CacheHierarchyOracle(profile, trace_gen.list_trace(uops, {0: [address]}))
        return oracle.access(static_index=0, iteration=0, bytes=16, is_store=False, cycle=10_000)

    assert penalty(0).extra_latency == 0
    assert penalty(56).extra_latency == 1  # crosses a 64 B line
    crossing = penalty(16 * KIB - 8)
    assert crossing.extra_latency == 29 and "PAGE_16K_CROSS" in crossing.causes


# ---- trace synthesis --------------------------------------------------------

def test_symbolic_trace_gives_each_pointer_its_own_array():
    profile = m4()
    trace = trace_gen.symbolic_trace(DOT_K8, profile, 64 * KIB)
    first = [trace.address(site, 0) for site, _, _ in trace.sites]
    assert len({a // (64 * KIB) for a in first}) == 2 and trace.period == 256


def test_symbolic_trace_refuses_to_guess():
    profile = m4()
    # A nested loop is traced as its innermost loop; the caller discloses that (see test_graceful_degradation).
    nested = loop_of("ldr q0, [x1], #16")
    nested.depth = 2
    assert trace_gen.symbolic_trace(nested, profile, MIB).period == MIB // 16
    with pytest.raises(trace_gen.TraceUnknown, match="cannot be derived"):
        trace_gen.symbolic_trace(loop_of("ldr x2, [x1]", "mul x1, x1, x3"), profile, MIB)
    # An address that is computed, but not from loaded data, is a different refusal: L1 timing is still honest.
    with pytest.raises(trace_gen.AddressUnderivable):
        trace_gen.symbolic_trace(loop_of("ldr q0, [x1]", "mul x1, x1, x3"), profile, MIB)


# ---- coherence warning ------------------------------------------------------

@pytest.mark.parametrize("source,warns", [
    ("alignas(64) std::atomic<int> head;", True),
    ("struct alignas(64) Slot { std::atomic<long> value; };", True),
    ("struct Q { std::atomic<int> a; char pad[64 - sizeof(std::atomic<int>)]; std::atomic<int> b; };", True),
    ("alignas(128) std::atomic<int> head;", False),
    ("alignas(64) float table[256];", False),
    ("// alignas(64) std::atomic<int> old;", False),
])
def test_coherence_granule_warning(source, warns):
    found = trace_gen.coherence_warnings(source)
    assert bool(found) == warns
    assert all(trace_gen.WARNING in w for w in found)


# ---- compare ----------------------------------------------------------------

@needs_clang
@needs_apple_sdk
def test_compare_shows_the_dram_wall():
    small = compare(NAIVE, FAST, M4, working_set_bytes=32 * KIB)
    large = compare(NAIVE, FAST, M4, working_set_bytes=64 * MIB)
    assert small["verification_card"]["roofline"]["after"]["regime"] == "L1_BOUND"
    assert large["verification_card"]["roofline"]["after"]["regime"] == "DRAM_BW_BOUND"
    assert large["speedup"] < 0.6 * small["speedup"]
    validate_trace(large["trace"])


UNTILED = """
#include <cstddef>
void kernel(float* y, const float* x, float a, std::size_t n) {
    for (int pass = 0; pass < 4; ++pass)
        for (std::size_t i = 0; i < n; ++i) y[i] = y[i] * a + x[i];
}
"""
TILED = """
#include <cstddef>
void kernel(float* y, const float* x, float a, std::size_t n) {
    constexpr std::size_t block = 4096;
    for (std::size_t start = 0; start < n; start += block) {
        const std::size_t end = start + block < n ? start + block : n;
        for (int pass = 0; pass < 4; ++pass)
            for (std::size_t i = start; i < end; ++i) y[i] = y[i] * a + x[i];
    }
}
"""
DRIVER = """
#include <cstddef>
void kernel(float*, const float*, float, std::size_t);
constexpr std::size_t N = 4u << 20;  // 16 MiB per array
static float x[N], y[N];
void archloop_run() { kernel(y, x, 0.5f, N); }
"""


@needs_native
def test_cache_blocking_escapes_the_dram_wall():
    result = compare(UNTILED, TILED, M4, address_source="native", driver=DRIVER)
    card = result["verification_card"]
    before, after = card["roofline"]["before"], card["roofline"]["after"]
    assert before["regime"] == "DRAM_BW_BOUND" and after["regime"] in ("L1_BOUND", "COMPUTE_BOUND")
    assert before["dram_bytes"] == pytest.approx(4 * after["dram_bytes"], rel=0.02)
    assert before["elements"] == after["elements"] == 16 * MIB
    assert result["speedup"] == pytest.approx(2.83, rel=0.05)
    assert card["directional_confidence"] == "High"
    assert card["functional_status"] == "not_run"
    validate_trace(result["trace"])


# ---- native execution is opt-in and sandboxed -------------------------------

def test_native_tracing_must_be_requested_explicitly():
    with pytest.raises(ValueError, match="native"):
        compare(UNTILED, TILED, M4, driver=DRIVER)
    with pytest.raises(ValueError, match="native"):
        compare(UNTILED, TILED, M4, address_source="native")


@needs_native
def test_traced_code_cannot_write_outside_or_read_user_files():
    probe = Path("/private/tmp/archloop-sandbox-probe")
    probe.unlink(missing_ok=True)
    kernel = f"""
    #include <cstdio>
    #include <cstdlib>
    void kernel() {{
        if (std::FILE* f = std::fopen("{probe}", "w")) {{ std::fclose(f); std::_Exit(11); }}
        if (std::FILE* f = std::fopen("{Path(__file__).resolve()}", "r")) {{ std::fclose(f); std::_Exit(12); }}
    }}
    """
    trace_gen.native_trace(kernel, "void kernel(); void archloop_run() { kernel(); }", m4())
    assert not probe.exists()


def test_profiles_carry_the_hierarchy():
    for name in (M1, M4):
        profile = loader.get_profile(name)
        assert profile["memory"]["hierarchy"]["page_cross_penalty"] == 28
        assert profile["provenance"]["/memory/hierarchy/l2_bytes_per_cycle"] == "estimate"
    cache = CacheModel(m4())
    assert cache.latency == {"L2": 14, "SLC": 54, "DRAM": 451}
    assert cache.bytes_per_cycle["dram"] * 4.512 == pytest.approx(102.0)
    with pytest.raises(ValueError, match="hierarchy"):
        CacheModel(loader.get_profile("llvm_cyclone_baseline"))
    assert json.dumps(m4()["memory"]["hierarchy"])
