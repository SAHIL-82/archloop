"""Oryon phase 4: caches, store forwarding, TLB, roofline and runtime regimes."""
import pytest

from simulators.engine import compare
from simulators.frontend import compiler_driver as driver
from simulators.oryon import engine, memory, reu, roofline, traces
from simulators.profiles import loader


@pytest.fixture(scope="module")
def oryon():
    return loader.get_profile("snapdragon-x-elite")


def assembly(lines):
    return "_f:\n.L1:\n" + "".join(f"\t{line}\n" for line in lines) + "\tsubs x20, x20, #1\n\tb.ne .L1\n"


def run(lines, **options):
    result = engine.evaluate(asm=assembly(lines), **options)
    assert result["status"] == "ok", result.get("reason")
    return result


def compiled(source, **options):
    try:
        return engine.evaluate(source, **options)
    except driver.CompileError as error:
        pytest.skip(f"no oryon-1 toolchain: {error}")


# ---- 16 KB way stride -------------------------------------------------------

def streams(count):
    return ([f"ldr x{k}, [x{10 + k}]" for k in range(count)]
            + [f"add x{10 + k}, x{10 + k}, #8" for k in range(count)])


def test_six_aliased_streams_are_flagged_but_still_hit():
    result = run(streams(6), working_set_bytes=6 * 2048, layout="aligned_16k")
    assert result["hazards"] == [traces.HAZARD]
    assert result["memory_per_iter"]["conflict_misses"] == 0


@pytest.mark.parametrize("count", [7, 8])
def test_more_streams_than_ways_thrash_far_below_capacity(count):
    aliased = run(streams(count), working_set_bytes=count * 2048, layout="aligned_16k")
    assert aliased["hazards"] == [traces.HAZARD]
    assert aliased["memory_per_iter"]["conflict_misses"] == pytest.approx(count)
    assert "L1D_CONFLICT_MISS" in aliased["stalls"]

    padded = run(streams(count), working_set_bytes=count * 2048)
    assert padded["hazards"] == [] and padded["memory_per_iter"]["conflict_misses"] == 0
    assert padded["cycles_per_iter"] < aliased["cycles_per_iter"] / 2
    assert any("16 KB-aligned" in note for note in padded["advisories"])


@pytest.mark.parametrize("stride,conflicts", [(16 * 1024, True), (16 * 1024 + 64, False)])
def test_a_16k_stride_conflicts_and_one_more_line_does_not(stride, conflicts):
    result = run(["ldr x1, [x0]", f"add x0, x0, #{stride}"], working_set_bytes=8 * stride)
    assert (traces.HAZARD in result["hazards"]) == conflicts
    assert (result["memory_per_iter"]["conflict_misses"] > 0.5) == conflicts


# ---- store-to-load forwarding -----------------------------------------------

@pytest.mark.parametrize("body,low,high,cause", [
    (["str x2, [x0]", "ldr x2, [x0]"], 9, 9, None),
    (["stur w2, [x0, #3]", "ldurb w2, [x0, #4]"], 9, 9, None),
    (["str w2, [x0]", "str w2, [x0, #4]", "ldr x2, [x0]"], 9, 9, None),
    (["sturh w2, [x0, #2]", "stur w2, [x0, #4]", "ldur x2, [x0, #2]"], 17, 23, "STLF_MERGE_FAIL"),
    ([f"strh w2, [x0, #{2 * k}]" for k in range(4)] + ["ldr x2, [x0]"], 17, 23, "STLF_MERGE_FAIL"),
    (["strb w2, [x0]", "ldr x2, [x0]"], 17, 23, "STLF_MERGE_FAIL"),
    (["stur x2, [x0, #60]", "ldur x2, [x0, #60]"], 40, 45, "STLF_64B_FAIL"),
])
def test_store_forwarding(body, low, high, cause):
    result = run(body, working_set_bytes=4096)
    assert low <= result["cycles_per_iter"] <= high
    assert {k for k in result["stalls"] if k.startswith("STLF")} == ({cause} if cause else set())


def test_explicit_addresses():
    result = run(["str x2, [x0]", "ldr x2, [x1]"], addresses={0: [0x1000], 1: [0x1000]})
    assert result["cycles_per_iter"] == 9


# ---- latencies --------------------------------------------------------------

@pytest.mark.parametrize("load,consumer,latency", [
    ("ldr x1, [x0]", "add x2, x1, x3", 4),
    ("ldur x1, [x0, #4]", "add x2, x1, x3", 6),
    ("ldur x1, [x0, #60]", "add x2, x1, x3", 6),
    ("ldr q1, [x0]", "add v2.4s, v1.4s, v3.4s", 5),
    ("ldur q1, [x0, #56]", "add v2.4s, v1.4s, v3.4s", 6),
])
def test_boundary_crossing_loads_take_six_cycles(load, consumer, latency):
    result = run([load, consumer], working_set_bytes=4096)
    issued = {e["seq"]: e["c"] for e in result["sim"].events if e["kind"] == "issue"}
    assert issued[1] - issued[0] == latency


CHASE = ["ldr x0, [x0]"]


@pytest.mark.parametrize("mib,cycles", [(0.0625, 3), (2, 18), (4, 18), (6, 32), (8, 45), (16, 110), (64, 412)])
def test_pointer_chase_latency_by_working_set(mib, cycles):
    result = run(CHASE, working_set_bytes=int(mib * 2**20), large_pages=True)
    assert result["cycles_per_iter"] == pytest.approx(cycles, rel=0.03)


def test_pointer_chasing_discloses_the_unmodeled_prefetcher():
    chase = run(CHASE, working_set_bytes=2**20)
    assert [d["code"] for d in chase["disclosures"]] == ["ORYON_0x8154_PREFETCHER_UNMODELED"]
    assert run(["ldr x1, [x0], #8"], working_set_bytes=2**20)["disclosures"] == []


def test_l2_is_inclusive(oryon):
    cache = memory.OryonCacheModel(oryon, 2**20)
    way_stride = oryon["memory"]["l2"]["size_kib"] * 1024 // 12
    cache.access(0, 0, 8, False)
    for k in range(1, 13):  # twelve more lines in the same L2 set evict the first
        cache.access(0, k * way_stride, 8, False)
        cache.l1.touch(0)
    assert 0 not in cache.l2 and 0 not in cache.l1 and 0 in cache.slc


# ---- roofline ---------------------------------------------------------------

DOT = ([f"ldp q{16 + 2 * k}, q{17 + 2 * k}, [x{k // 4}, #{32 * (k % 4)}]" for k in range(8)]
       + [f"fmla v{k}.4s, v{16 + k}.4s, v{24 + k}.4s" for k in range(8)]
       + ["add x0, x0, #128", "add x1, x1, #128"])


def test_ridge_points(oryon):
    assert roofline.ridges(oryon) == {"l1d_fp32": 0.5, "dram_fp32_peak": 0.95, "dram_fp32_sustained": 1.14,
                                      "dram_fp32_single_core_cap": 1.28}


def test_streaming_dot_is_below_the_l1_ridge():
    point = run(DOT, working_set_bytes=64 * 1024)["roofline"]
    assert point["flops_per_l1_byte"] == 0.25 < point["ridges"]["l1d_fp32"]
    assert (point["binding"], point["regime"]) == ("load_ports", "L1_BOUND")


def test_reused_fma_is_above_the_l1_ridge():
    body = ["ldr q16, [x0], #16"] + [f"fmla v{k}.4s, v16.4s, v31.4s" for k in range(16)]
    point = run(body, working_set_bytes=64 * 1024)["roofline"]
    assert point["flops_per_l1_byte"] > point["ridges"]["l1d_fp32"]
    assert (point["binding"], point["regime"]) == ("compute", "COMPUTE_BOUND")


def test_large_streaming_dot_hits_the_dram_wall():
    result = run(DOT, working_set_bytes=32 * 2**20)
    point = result["roofline"]
    assert (point["binding"], point["regime"]) == ("dram_bandwidth", "DRAM_BW_BOUND")
    assert 85 <= point["dram_gb_per_s"] <= 101
    assert result["sim"].report[0]["bottleneck"] == "dram_bandwidth"


# ---- TLB --------------------------------------------------------------------

def test_random_access_within_dtlb_reach_does_not_miss():
    assert run(CHASE, working_set_bytes=512 * 1024)["memory_per_iter"]["dtlb_misses"] == 0


def test_large_pages_clear_the_dtlb_wall():
    small = run(CHASE, working_set_bytes=4 * 2**20)
    large = run(CHASE, working_set_bytes=4 * 2**20, large_pages=True)
    assert small["memory_per_iter"]["dtlb_misses"] > 0.5 and "L1_DTLB_MISS" in small["stalls"]
    assert large["memory_per_iter"]["dtlb_misses"] == 0
    assert large["cycles_per_iter"] < small["cycles_per_iter"]


@pytest.mark.parametrize("contiguous,walks", [(False, True), (True, False)])
def test_coalescing_extends_l2_tlb_reach(oryon, contiguous, walks):
    cache = memory.OryonCacheModel(oryon, 48 * 2**20, contiguous_pages=contiguous)
    for _ in range(2):
        cache.reset_counts()
        for page in range(48 * 256):  # 48 MB of 4 KB pages: past 32 MB, within 128 MB
            cache.access(0, page * 4096, 8, False)
    assert (cache.traffic.page_walks > 0) == walks


# ---- regimes ----------------------------------------------------------------

def test_clock_modes_scale_core_bound_time():
    boost, sustained = run(DOT, working_set_bytes=65536), \
        run(DOT, working_set_bytes=65536, clock_mode="sustained_ultrabook")
    assert (boost["clock_ghz"], sustained["clock_ghz"]) == (4.0, 2.7)
    assert boost["cycles_per_iter"] == sustained["cycles_per_iter"]
    assert sustained["ns_per_iter"] / boost["ns_per_iter"] == pytest.approx(4.0 / 2.7, rel=1e-3)
    assert run(DOT, clock_mode="all_core_peak")["clock_ghz"] == 3.4


def test_dram_latency_stays_in_nanoseconds():
    boost = run(CHASE, working_set_bytes=64 * 2**20, large_pages=True, clock_mode="sustained_ultrabook")
    assert boost["ns_per_iter"] == pytest.approx(103, rel=0.02)


@pytest.mark.parametrize("option", [{"clock_mode": "turbo"}, {"abi": "x64"}, {"layout": "random"}])
def test_unknown_regimes_are_rejected(option):
    with pytest.raises(ValueError):
        run(CHASE, working_set_bytes=4096, **option)


@pytest.mark.parametrize("line", ["fadd v16.4s, v0.4s, v1.4s", "add x13, x13, #1"])
def test_arm64ec_rejects_registers_it_does_not_have(line):
    assert run([line])["abi_report"] is None
    with pytest.raises(ValueError, match="ARM64EC cannot use"):
        run([line], abi="arm64ec")


SUM = """float f(const float* __restrict__ x, const float* __restrict__ y, long n) {
  float s = 0; for (long i = 0; i < n; ++i) s += x[i] * y[i]; return s;
}"""
ICALL = """float f(const float* x, long n, float (*g)(float)) {
  float s = 0; for (long i = 0; i < n; ++i) s += g(x[i]); return s;
}"""


def test_arm64ec_compile_stays_within_16_vector_registers():
    result = compiled(SUM, abi="arm64ec", working_set_bytes=32768)  # evaluate would raise on v16-v31
    assert result["status"] == "ok"
    assert result["abi_report"]["neon_registers_used_in_loop"] <= 16
    assert result["abi_report"]["indirect_call_sites"] == 0


def test_arm64ec_flags_indirect_calls():
    result = compiled(ICALL, abi="arm64ec")
    assert result["status"] == "unmodeled" and "function call" in result["reason"]
    assert result["abi_report"]["indirect_call_sites"] == 1
    assert result["abi_report"]["icall_check_cycles_per_call_estimate"] > 0


def test_atomics_raise_the_coherence_warning():
    warning, = run(["ldadd x1, x2, [x0]"])["coherence_warnings"]
    assert warning["latency_ns"] == {"intra_cluster": [25, 37], "adjacent_cluster": [91, 109],
                                     "distant_cluster": [111, 130]}
    assert run(["add x1, x1, #1"])["coherence_warnings"] == []


# ---- guards -----------------------------------------------------------------

def test_cracked_accesses_keep_their_addresses(oryon):
    body = engine.decode.parse(assembly(["ld4 {v0.4s, v1.4s, v2.4s, v3.4s}, [x0], #64",
                                         "st4 {v0.4s, v1.4s, v2.4s, v3.4s}, [x1], #64"]), oryon)
    loop = engine.aarch64_parser.hot_loop(body)
    trace, _ = traces.build(loop, oryon, working_set_bytes=8192)
    assert sum(size for _, size, _ in trace.sites) == 128
    loads = [trace.address(site, 0) for site, _, store in trace.sites if not store]
    assert loads == [loads[0] + 16 * k for k in range(4)]


def test_without_addresses_the_core_study_is_unchanged():
    result = run(DOT)
    assert result["memory_per_iter"] is None and result["study"] == reu.LABEL
    assert result["unmodeled"] == reu.UNMODELED


def test_oryon_is_still_hidden_and_refused(oryon):
    assert oryon["id"] not in loader.list_profiles()
    with pytest.raises(compare.UnmodeledProcessor):
        compare.profile_at(oryon["id"])
