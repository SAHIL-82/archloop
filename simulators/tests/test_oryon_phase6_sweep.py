"""Oryon phase 6: the cross-chip validation sweep. The same rows `scripts.validation_sweep` prints."""
import pytest

from simulators.engine import compare
from simulators.oryon.scripts import validation_sweep as sweep
from simulators.tests.test_oryon_phase1 import needs_oryon_clang

pytestmark = needs_oryon_clang
STRIDE = "L1D_16KB_WAY_STRIDE"


@pytest.fixture(scope="module")
def results():
    return sweep.rows()


@pytest.fixture(scope="module")
def oryon(results):
    return {(r["kernel"], r["variant"]): r for r in results if r["profile"] == sweep.ORYON}


def test_vectorized_dot_is_much_faster_in_l1(oryon):
    row = oryon["1 dot", "neon"]
    assert row["speedup"] > 4 and row["regime"] == "l1_compute" and row["error_pct"] == [5, 15]


def test_reused_fma_is_compute_bound_above_the_l1_ridge(oryon):
    row = oryon["2 reused fma", "32 KiB"]
    assert row["bottleneck"] == "compute" and row["flops_per_byte"] > 0.5


@pytest.mark.parametrize("variant", ["dot 24 MiB", "saxpy 24 MiB"])
def test_streaming_stops_at_the_single_core_dram_cap(oryon, variant):
    row = oryon["3 streaming", variant]
    assert row["bottleneck"] == "dram_bandwidth" and 95 <= row["dram_gbs"] <= 101
    assert row["regime"] == "dram_irregular"


def test_arm64ec_spills_a_tile_that_classic_arm64_holds(oryon):
    classic, ec = oryon["4 gemm tile", "classic_arm64"], oryon["4 gemm tile", "arm64ec"]
    assert classic["stack_accesses"] == 0 and classic["abi_report"] is None
    assert ec["stack_accesses"] > 10 and ec["cycles_per_iter"] > 1.3 * classic["cycles_per_iter"]
    report = ec["abi_report"]
    assert report["neon_registers_used_in_loop"] == report["neon_registers_available"] == 16
    assert report["register_tile_pressure"]


def test_stencil_moves_from_l1_to_l2(oryon):
    assert oryon["5a stencil", "32 KiB"]["regime"] == "l1_compute"
    for size in ("4 MiB", "8 MiB"):
        row = oryon["5a stencil", size]
        assert row["bottleneck"] == "l2_bandwidth" and row["regime"] == "l2_tiled"


def test_l2_latency_steps_from_18_to_45_cycles(oryon):
    cycles = [oryon["5b chase 2M pages", f"{mib} MiB"]["cycles_per_iter"] for mib in (2, 6, 8)]
    assert cycles == pytest.approx([18, 32, 45], abs=1)


def test_soa_clears_the_structure_load_badge(oryon):
    aos, soa = oryon["6 rgba", "aos ld4/st4"], oryon["6 rgba", "soa"]
    assert "LD34_UOP_EXPLOSION" in aos["badges"] and "LD34_UOP_EXPLOSION" not in soa["badges"]
    assert soa["speedup"] > 1.2


def test_padding_clears_the_16k_stride_conflict(oryon):
    aligned, padded = oryon["7 16k stride", "aligned_16k"], oryon["7 16k stride", "packed + 64 B pad"]
    assert STRIDE in aligned["badges"] and aligned["conflict_misses"] > 1
    assert STRIDE not in padded["badges"] and padded["conflict_misses"] == 0


def test_measured_conflicts_are_flagged_without_a_static_hazard(oryon):
    nudged = oryon["7 16k stride", "aligned + 64 B each"]
    assert nudged["conflict_misses"] >= 0.5 and STRIDE in nudged["badges"]


def test_only_the_stride_kernel_reports_conflicts(oryon):
    assert {kernel for (kernel, _), row in oryon.items() if STRIDE in row["badges"]} == {"7 16k stride"}


def test_no_row_runs_faster_than_its_throughput_bound(oryon):
    assert [key for key, row in oryon.items() if sweep.below_floor(row)] == []


def test_l2_streaming_stores_run_at_the_l2_bound(oryon):
    row = oryon["3 streaming", "saxpy 4 MiB"]
    assert row["bottleneck"] == "l2_bandwidth" and row["floor"] == pytest.approx(3.0)
    assert row["cycles_per_iter"] == pytest.approx(3.0, rel=0.01)


@pytest.mark.parametrize("variant", ["aligned_16k", "aligned + 64 B each"])
def test_packed_arrays_beat_16k_conflicting_ones(oryon, variant):
    packed, conflicting = oryon["7 16k stride", "packed + 64 B pad"], oryon["7 16k stride", variant]
    assert packed["cycles_per_iter"] < conflicting["cycles_per_iter"]
    assert not sweep.below_floor(conflicting) and not sweep.below_floor(packed)


def test_large_pages_clear_the_dtlb_wall(oryon):
    small, large = oryon["8 chase", "4 KiB pages"], oryon["8 chase", "2 MiB pages"]
    assert "DTLB_896KB_WALL" in small["badges"] and "DTLB_896KB_WALL" not in large["badges"]
    assert large["speedup"] > 1.2


def test_multiply_high_clears_the_divide_trap(oryon):
    divide, multiply = oryon["9 int divide", "sdiv"], oryon["9 int divide", "multiply-high"]
    assert "SDIV_VECTORIZATION_TRAP" in divide["badges"] and multiply["badges"] == []
    assert multiply["speedup"] > 4


def test_atomics_raise_the_coherence_cliff_and_widest_band(oryon):
    row = oryon["10 atomic add", "relaxed"]
    assert "CLUSTER_COHERENCE_CLIFF" in row["badges"] and row["error_pct"] == [25, 35]


@pytest.mark.parametrize("profile", sweep.OTHERS)
def test_other_chips_run_the_portable_kernels(results, profile):
    rows = {(r["kernel"], r["variant"]): r for r in results if r["profile"] == profile}
    assert len(rows) == 7 and all(r["cycles_per_element"] > 0 for r in rows.values())
    assert rows["1 dot", "neon/simd"]["speedup"] > 2 and rows["9 int divide", "multiply-high"]["speedup"] > 2
    assert all(r["badges"] == [] and r["regime"] is None for r in rows.values())


@pytest.mark.parametrize("original, optimized", [(sweep.SCALAR_DOT, sweep.DOT), (sweep.SDIV, sweep.MULH)],
                         ids=["dot", "divide"])
def test_compare_agrees_end_to_end(original, optimized):
    result = compare.compare(original, optimized, sweep.ORYON, working_set_bytes=sweep.L1)
    card = result["verification_card"]
    assert card["directional_confidence"] == "High" and card["predicted_speedup_range"][0] > 1
