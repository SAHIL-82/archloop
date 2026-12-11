"""x86-64 phase 4: cache hierarchy, load/store hazards, DDR5 roofline and the kernel runner.

Everything here is model behaviour. Nothing is validated on hardware.
"""
from functools import lru_cache

import pytest

from simulators.engine import compare as mseries
from simulators.engine.trace_gen import TraceUnknown
from simulators.profiles import loader as mseries_profiles
from simulators.x86 import (asm_parser, cache_sim, lsu_hazards, profile_loader, roofline, runner, uops_db,
                            x86_compiler)
from simulators.x86.lsu_hazards import Access

needs_tools = pytest.mark.skipif(
    not (x86_compiler.find_clang() and x86_compiler.find_llvm_tool("llvm-mc")
         and x86_compiler.find_llvm_tool("llvm-objdump")),
    reason="needs clang++, llvm-mc and llvm-objdump")

SKL, RPC, ZEN4, ZEN5 = "intel_skylake", "intel_raptor_cove", "amd_zen4", "amd_zen5"
TARGETS = (SKL, RPC, ZEN4, ZEN5)
KIB, MIB = 1024, 1024 * 1024

DOT = """
double dot(const double* __restrict a, const double* __restrict b, long n) {
    double sum = 0.0;
    #pragma clang loop interleave_count(%d)
    for (long i = 0; i < n; ++i) sum += a[i] * b[i];
    return sum;
}
"""


@lru_cache(maxsize=None)
def profile(target):
    return profile_loader.get_profile(target)


def hand(body, target):
    asm = f".intel_syntax noprefix\nkernel:\n.LBB0_1:\n{body}\n"
    return asm_parser.hot_loop(asm_parser.parse(asm, profile(target)), profile(target))


def analyze(body, target, **kwargs):
    return runner.analyze_loop(hand(body, target), profile(target), **kwargs)


@lru_cache(maxsize=None)
def dot(target, working_set, **kwargs):
    return runner.simulate_kernel(DOT % 8, target, working_set_bytes=working_set, **kwargs)


@pytest.mark.parametrize("target", TARGETS)
def test_profiles_carry_the_specified_hierarchy(target):
    profile_loader.validate_profile(profile(target))
    memory = profile(target)["memory"]
    expected = {SKL: (32, 8, 256, 4, 1536, 44), RPC: (48, 12, 2048, 16, 2048, 48),
                ZEN4: (32, 8, 1024, 8, 3072, 49), ZEN5: (48, 12, 1024, 16, 4096, 46)}[target]
    assert (memory["l1d"]["size_kib"], memory["l1d"]["ways"], memory["l2"]["size_kib"], memory["l2"]["ways"],
            memory["l2_tlb_entries"], memory["l3_or_slc"]["latency_cycles"]) == expected
    model = cache_sim.X86CacheModel(profile(target))
    assert model.latency["SLC"] == expected[-1] and model.l1_line == 64


# ---- the DDR5 roofline wall (case study A) -----------------------------------

@needs_tools
def test_l1_resident_dot_runs_at_core_speed():
    gflops = {target: dot(target, 16 * KIB)["roofline"]["attainable_gflops"] for target in TARGETS}
    assert gflops[ZEN5] > gflops[RPC] > max(gflops[SKL], gflops[ZEN4])
    for target in TARGETS:
        view = dot(target, 16 * KIB)
        assert view["roofline"]["regime"] == "L1_BOUND" and view["cache"]["served_by"] == "L1"
        assert view["cache"]["hit_rates"]["L1D"] == 1.0
        assert view["roofline"]["kernel_arithmetic_intensity"] == 0.125


@needs_tools
@pytest.mark.parametrize("target, dram_gbs", [(SKL, 60), (RPC, None), (ZEN4, None), (ZEN5, None)])
def test_dot_collapses_onto_the_dram_ceiling(target, dram_gbs):
    view = dot(target, 48 * MIB, dram_gbs=dram_gbs)
    point = view["roofline"]
    assert point["binding"] == "dram_bandwidth" and point["regime"] == "DRAM_BW_BOUND"
    assert view["cache"]["served_by"] == "DRAM" and view["cache"]["hit_rates"]["L3"] == 0.0
    assert point["arithmetic_intensity"] == 0.125
    assert 7.5 <= point["attainable_gflops"] <= 11.25
    assert point["attainable_gflops"] == pytest.approx(0.125 * point["dram_ceiling_gbs"], rel=0.01)
    assert point["attainable_gflops"] < dot(target, 16 * KIB)["roofline"]["attainable_gflops"] / 3
    assert point["ridge_point"] > point["arithmetic_intensity"]  # left of the ridge: memory bound


@needs_tools
def test_skylake_ddr4_default_is_lower():
    assert dot(SKL, 48 * MIB)["roofline"]["attainable_gflops"] == pytest.approx(3.6, abs=0.1)


def test_ceilings_are_ordered():
    for target in TARGETS:
        rates = roofline.bandwidths_gbs(profile(target))
        assert rates["L1D"] >= rates["L2"] >= rates["L3"] > rates["DRAM"]
    assert roofline.peak_gflops(profile(ZEN5)) == 2 * roofline.peak_gflops(profile(ZEN4))
    with pytest.raises(ValueError):
        roofline.dram_ceiling_gbs(profile(RPC), 0)


# ---- inclusion policies -----------------------------------------------------

def walk(target, size):
    model = cache_sim.X86CacheModel(profile(target))
    report = cache_sim.simulate(profile(target), cache_sim.streams_for(size, stride=64), model=model)
    return model, report


def same_set_walk(target):
    """Cycle through L2-ways + L3-ways lines that all map to one L2 set and one L3 set."""
    memory = profile(target)["memory"]
    l3_ways = memory["hierarchy"]["slc_ways"]
    apart = memory["l3_or_slc"]["size_kib"] * KIB // l3_ways  # one L3 set again, and one L2 set
    lines = [(n * apart, 8, False) for n in range(memory["l2"]["ways"] + l3_ways)]
    return cache_sim.simulate_trace(profile(target), lines * 4, warm=True), len(lines) * 4


def test_skylake_inclusive_l3_adds_no_capacity():
    report, accesses = same_set_walk(SKL)  # 20 lines, 16 ways of L3: the L2's 4 do not help
    assert report.traffic.line_hits["DRAM"] == accesses
    model, _ = walk(SKL, 16 * MIB)
    assert model.lines_in("L2") <= model.lines_in("L3")
    assert model.lines_in("L1") <= model.lines_in("L3")
    assert len(model.lines_in("L2") | model.lines_in("L3")) == 8 * MIB // 64


@pytest.mark.parametrize("target", [ZEN4, ZEN5])
def test_zen_exclusive_victim_l3_adds_the_l2(target):
    report, accesses = same_set_walk(target)  # L2 ways + 16: all stay on chip
    assert report.traffic.line_hits["SLC"] == accesses and report.traffic.dram_bytes == 0
    model, _ = walk(target, 48 * MIB)
    assert not model.lines_in("L2") & model.lines_in("L3")
    assert len(model.lines_in("L2") | model.lines_in("L3")) == (32 + 1) * MIB // 64


def test_raptor_cove_non_inclusive_l3_keeps_a_line_it_served():
    model, report = walk(RPC, 4 * MIB)
    assert report.served_by == "L3"
    assert model.lines_in("L2") & model.lines_in("L3")
    fresh = cache_sim.X86CacheModel(profile(RPC))
    cache_sim.simulate_trace(profile(RPC), [(0, 8, False)], model=fresh)
    assert 0 in fresh.lines_in("L2") and 0 not in fresh.lines_in("L3")  # memory fills L2 only


def test_dirty_lines_are_written_back_to_dram():
    for target in TARGETS:
        streams = cache_sim.streams_for(48 * MIB, stride=64, stores=(0,))
        report = cache_sim.simulate(profile(target), streams)
        assert report.traffic.dram_write_bytes == pytest.approx(48 * MIB, rel=0.02)


def test_explicit_address_trace():
    report = cache_sim.simulate_trace(profile(RPC), [(n * 64, 8, False) for n in range(100)], warm=True)
    assert report.hit_rates["L1D"] == 1.0 and report.working_set_bytes == 6400


# ---- memory-level parallelism ------------------------------------------------

def test_littles_law_ranks_by_outstanding_misses():
    rate = {target: roofline.littles_law(profile(target)) for target in TARGETS}
    assert rate[ZEN5]["gbs"] > rate[ZEN4]["gbs"] > rate[RPC]["gbs"] > rate[SKL]["gbs"]
    assert rate[RPC]["uncapped_gbs"] == 16 * 64 / 80 and rate[RPC]["l2_queue_gbs"] == 48 * 64 / 80
    assert rate[ZEN5]["uncapped_gbs"] == 124 * 64 / 80
    assert rate[ZEN5]["gbs"] == roofline.dram_ceiling_gbs(profile(ZEN5))  # capped by DRAM


@needs_tools
def test_unpredictable_misses_are_latency_bound():
    view = dot(RPC, 48 * MIB, pattern="random")
    assert view["roofline"]["binding"] == "memory_latency"
    assert view["roofline"]["regime"] == "DRAM_LATENCY_BOUND"
    assert view["roofline"]["attainable_gflops"] < dot(RPC, 48 * MIB)["roofline"]["attainable_gflops"] / 3
    assert view["cache"]["avg_load_latency_cycles"] > 100


# ---- 4K aliasing and store forwarding ----------------------------------------

P = 0x100000


def hazards(store, load, target=SKL):
    return lsu_hazards.detect([store, load], profile(target))


@pytest.mark.parametrize("target", TARGETS)
def test_4k_aliasing_and_the_64_byte_fix(target):
    found = hazards(Access(P, 8, True), Access(P + 4096, 8, False), target)
    assert [(h.kind, h.cycles) for h in found] == [("alias_4k", 5)]
    assert "+64B" in found[0].fix
    assert hazards(Access(P, 8, True), Access(P + 4160, 8, False), target) == []
    assert hazards(Access(P, 8, True), Access(P + 64, 8, False), target) == []  # same page


def test_aliasing_wraps_around_the_page():
    assert [h.kind for h in hazards(Access(P + 4092, 8, True), Access(P + 8192, 8, False))] == ["alias_4k"]


@pytest.mark.parametrize("target", TARGETS)
def test_wider_or_partial_load_fails_to_forward(target):
    for load in (Access(P, 16, False), Access(P + 4, 8, False)):
        found = hazards(Access(P, 8, True), load, target)
        assert [(h.kind, h.cycles) for h in found] == [("stlf_fail", 13)]
    two_stores = lsu_hazards.detect([Access(P, 8, True), Access(P + 8, 8, True), Access(P, 16, False)],
                                    profile(target))
    assert [h.kind for h in two_stores] == ["stlf_fail"]


@pytest.mark.parametrize("target, cycles", [(SKL, 5), (RPC, 1.01), (ZEN4, 7), (ZEN5, 6)])
def test_forwarding_latency(target, cycles):
    found = hazards(Access(P, 8, True), Access(P, 8, False), target)
    assert [(h.kind, h.cycles) for h in found] == [("store_forward", cycles)]


@pytest.mark.parametrize("mode", ["sib_indexed", "rip_relative"])
def test_raptor_cove_indexed_addressing_disables_fsfp(mode):
    for store, load in ((Access(P, 8, True, mode), Access(P, 8, False)),
                        (Access(P, 8, True), Access(P, 8, False, mode))):
        found = hazards(store, load, RPC)
        assert [(h.kind, h.cycles) for h in found] == [("fsfp_disabled", 5.1)]


def test_forwarding_across_a_cache_line_costs_more():
    found = hazards(Access(P + 60, 8, True), Access(P + 60, 8, False))
    assert found[0].cycles == 10 and "64-byte line" in found[0].message


COUNTER = "add qword ptr [rdi], rax\ndec rcx\njne .LBB0_1"
INDEXED_COUNTER = "add qword ptr [rdi + rbx*8], rax\ndec rcx\njne .LBB0_1"


@needs_tools
@pytest.mark.parametrize("target, body, cycles", [
    (SKL, COUNTER, 6.0), (RPC, COUNTER, 2.01), (RPC, INDEXED_COUNTER, 6.1), (ZEN4, COUNTER, 8.0),
])
def test_loop_carried_forwarding_sets_the_pace(target, body, cycles):
    result, _, found = analyze(body, target)
    assert result.cycles_per_iter == pytest.approx(cycles)
    assert result.binding_bottleneck == "store_forwarding"
    assert result.roofline["regime"] == "LSU_HAZARD_BOUND"
    assert found[0].distance == 1


@needs_tools
def test_forwarding_off_the_loop_chain_does_not_limit_throughput():
    body = "mov qword ptr [rdi], rax\nmov rbx, qword ptr [rdi]\nadd rdi, 8\ncmp rdi, rdx\njne .LBB0_1"
    result, _, found = analyze(body, SKL)
    assert [h.kind for h in found] == ["store_forward"]
    assert "store_forwarding" not in result.bounds and result.cycles_per_iter == result.bounds["in_core"]


ALIASED = "mov qword ptr [rdi], rax\nmov rbx, qword ptr [rdi + %d]\nadd rdi, 8\ncmp rdi, rdx\njne .LBB0_1"


@needs_tools
def test_aliasing_loop_pays_a_stall_until_offset():
    slow, _, found = analyze(ALIASED % 4096, SKL)
    fast, _, none = analyze(ALIASED % 4160, SKL)
    assert [h.kind for h in found] == ["alias_4k"] and none == []
    assert slow.bounds["lsu_stall"] == 5
    assert slow.cycles_per_iter == pytest.approx(fast.cycles_per_iter + 5)
    assert slow.binding_bottleneck == "lsu_4k_alias"


@needs_tools
def test_aliasing_between_arrays_needs_their_addresses():
    body = "mov qword ptr [rdi + 8*rcx], rax\nmov rbx, qword ptr [rsi + 8*rcx]\ninc rcx\ncmp rcx, rdx\njne .LBB0_1"
    unknown, _, none = analyze(body, SKL)
    assert none == [] and any("layout" in note for note in unknown.unmodeled)
    _, _, found = analyze(body, SKL, arrays={"rdi": 0x10000, "rsi": 0x30000})
    assert [h.kind for h in found] == ["alias_4k"]


@needs_tools
def test_atomic_advisories():
    body = "lock add qword ptr [rdi], rax\ndec rcx\njne .LBB0_1"
    intel = {h.kind for h in analyze(body, SKL)[2]}
    assert {"lock", "adjacent_line"} <= intel
    assert "adjacent_line" not in {h.kind for h in analyze(body, ZEN4)[2]}
    assert "split_lock" in {h.kind for h in analyze(body, SKL, arrays={"rdi": 0x1003C})[2]}


@needs_tools
def test_split_line_and_avx512_notes():
    body = "vmovupd zmm0, zmmword ptr [rdi]\nadd rdi, 64\ncmp rdi, rdx\njne .LBB0_1"
    kinds = {h.kind for h in analyze(body, SKL, arrays={"rdi": 0x10008})[2]}
    assert {"split_line", "avx512_license"} <= kinds


def test_64_byte_padding_advisory_is_intel_only():
    source = "struct Counters { alignas(64) std::atomic<long> a; alignas(64) std::atomic<long> b; };"
    assert any("128-byte" in w for w in runner._memory_warnings(source, profile(RPC), None, []))
    assert runner._memory_warnings(source, profile(ZEN4), None, []) == []


# ---- TLB reach ---------------------------------------------------------------

@pytest.mark.parametrize("target, reach_mib", [(SKL, 6), (RPC, 8), (ZEN4, 12), (ZEN5, 16)])
def test_huge_page_advisory(target, reach_mib):
    assert cache_sim.tlb_advisory(profile(target), reach_mib * MIB)["warning"] is None
    streams = cache_sim.streams_for(2 * reach_mib * MIB, stride=64)
    small = cache_sim.simulate(profile(target), streams)
    huge = cache_sim.simulate(profile(target), streams, page_bytes=cache_sim.PAGE_2M)
    assert "2 MiB huge pages" in small.tlb["warning"] and huge.tlb["warning"] is None
    assert small.traffic.page_walks > 0 and huge.traffic.page_walks == 0


# ---- the runner --------------------------------------------------------------

@needs_tools
def test_refusals():
    with pytest.raises(TraceUnknown):
        analyze("mov rax, qword ptr [rax]\ndec rcx\njne .LBB0_1", SKL, working_set_bytes=MIB)
    result, report, _ = analyze("mov rax, qword ptr [rax]\ndec rcx\njne .LBB0_1", SKL)
    assert report is None and any("hazards not checked" in note for note in result.unmodeled)
    # Hand-written SIMD whose lanes the addresses prove (as on AArch64): 32 bytes of doubles is 4.
    contiguous = """typedef double v4 __attribute__((vector_size(32)));
    void f(v4* __restrict a, long n) {
        #pragma clang loop unroll(disable)
        for (long i = 0; i < n; ++i) a[i] += a[i]; }"""
    assert runner.simulate_kernel(contiguous, SKL)["elements_per_iter"] == 4
    # Every third vector: the loads skip data, so the count cannot be proved and the caller must give it.
    vectors = """typedef double v4 __attribute__((vector_size(32)));
    void f(v4* __restrict a, long n) {
        #pragma clang loop unroll(disable)
        for (long i = 0; i < n; ++i) a[3 * i] += a[3 * i]; }"""
    with pytest.raises(mseries.WorkUnknown, match="work_per_iter"):
        runner.compare(vectors, vectors, SKL)
    assert runner.simulate_kernel(vectors, SKL)["elements_per_iter"] is None
    assert runner.compare(vectors, vectors, SKL, work_per_iter=(4, 4))["speedup"] == 1.0


@needs_tools
def test_runner_returns_the_m_series_shape():
    apple = next(i for i in mseries_profiles.list_profiles() if i.startswith("apple"))
    arm = mseries.simulate_kernel(DOT % 8, apple, working_set_bytes=16 * KIB)
    x86 = dot(ZEN4, 16 * KIB)
    assert set(arm) <= set(x86)
    assert {"regime", "arithmetic_intensity", "attainable_gflops", "dram_gb_per_s", "binding",
            "cycles_per_element"} <= set(x86["roofline"])
    result, _, _ = runner.analyze_loop(hand("add rax, 1\ncmp rax, rdx\njne .LBB0_1", ZEN4), profile(ZEN4))
    assert result.roofline["regime"] and result.to_dict()["roofline"] == result.roofline


@needs_tools
def test_compare_card():
    result = runner.compare(DOT % 1, DOT % 8, RPC, working_set_bytes=16 * KIB)
    card = result["verification_card"]
    assert result["speedup"] > 2 and card["directional_confidence"] == "High"
    assert (card["bottleneck_before"], card["bottleneck_after"]) == ("dependency_chain", "load_ports")
    assert card["functional_status"] == "not_run" and "Not measured" in card["calibration_note"]
    assert card["work_per_iter"]["original"] == 4 and card["work_per_iter"]["optimized"] == 32
    assert set(result["pipelines"]) == {"before", "after"} and result["trace"]["events"]


@needs_tools
def test_sustained_clock_lowers_gflops():
    sustained = dot(RPC, 16 * KIB, clock_mode="sustained")
    assert sustained["clock_ghz"] < dot(RPC, 16 * KIB)["clock_ghz"]
    assert sustained["roofline"]["attainable_gflops"] < dot(RPC, 16 * KIB)["roofline"]["attainable_gflops"]
    with pytest.raises(uops_db.UnmodeledInstruction):
        analyze("vaddpd zmm0, zmm1, zmm2\ndec rax\njne .LBB0_1", RPC)
