import json
import re
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from simulators.engine import analytical, ooo_sim, spu_adapter
from simulators.engine.compare import WorkUnknown, compare, confidence, work_per_iteration
from simulators.engine.memory import MemoryAccess
from simulators.engine.model import UnmodeledInstruction
from simulators.frontend import aarch64_parser as parser
from simulators.frontend import compiler_driver as driver
from simulators.profiles import loader
from simulators.tests.test_phase1_m_series import needs_apple_sdk

SIM_DIR = Path(__file__).resolve().parents[1]
M1, M3, M4, CYCLONE = "apple_m1_firestorm", "apple_m3_everest", "apple_m4_everest", "llvm_cyclone_baseline"


def loop_of(*body, counter="x11", step=1):
    asm = "\n".join(["_f:", "LBB0_1:", *body, f"subs {counter}, {counter}, #{step}", "b.ne LBB0_1", "ret"])
    return parser.hot_loop(parser.parse_asm(asm))


# What Clang 21 emits for the FP32 dot product (4 accumulators, then 8).
DOT_K4 = loop_of(
    "ldp q4, q5, [x9, #-32]", "ldp q6, q7, [x9], #64", "ldp q16, q17, [x10, #-32]", "ldp q18, q19, [x10], #64",
    "fmla.4s v0, v16, v4", "fmla.4s v1, v17, v5", "fmla.4s v2, v18, v6", "fmla.4s v3, v19, v7", step=16)
DOT_K8 = loop_of(
    "ldp q16, q17, [x9, #-64]", "ldp q18, q19, [x9, #-32]", "ldp q20, q21, [x9]", "ldp q22, q23, [x10, #-64]",
    "ldp q24, q25, [x10, #-32]", "fmla.4s v0, v22, v16", "fmla.4s v1, v23, v17", "fmla.4s v2, v24, v18",
    "ldp q16, q17, [x10]", "fmla.4s v5, v25, v19", "fmla.4s v3, v16, v20", "fmla.4s v6, v17, v21",
    "ldp q16, q17, [x9, #32]", "ldp q18, q19, [x10, #32]", "fmla.4s v7, v18, v16", "fmla.4s v4, v19, v17",
    "add x9, x9, #128", "add x10, x10, #128", step=32)


def per_16_floats(loop, floats, name):
    profile = loader.get_profile(name)
    steady = analytical.analyze(loop, profile)
    sim = ooo_sim.simulate(loop, profile)
    return steady, steady.cycles_per_iter * 16 / floats, sim.cycles_per_iter * 16 / floats


# ---- calibration ------------------------------------------------------------

@pytest.mark.parametrize("loop,floats,name,cycles,binding", [
    (DOT_K4, 16, M1, 4.0, "dependency_chain"),
    (DOT_K4, 16, M3, 4.0, "dependency_chain"),
    (DOT_K4, 16, M4, 3.0, "dependency_chain"),
    (DOT_K4, 16, CYCLONE, 8.0, "dependency_chain"),
    (DOT_K8, 32, M1, 8 / 3, "load_ports"),
    (DOT_K8, 32, M3, 8 / 3, "load_ports"),
    (DOT_K8, 32, M4, 8 / 3, "load_ports"),
    (DOT_K8, 32, CYCLONE, 4.0, "dependency_chain"),  # chain and load bandwidth tie at 8c
])
def test_dot_product_calibration(loop, floats, name, cycles, binding):
    steady, predicted, simulated = per_16_floats(loop, floats, name)
    assert predicted == pytest.approx(cycles, rel=0.02)
    assert simulated == pytest.approx(predicted, rel=0.05)
    assert steady.binding_bottleneck == binding


def test_dot_product_ratios():
    def cycles(loop, floats, name):
        return per_16_floats(loop, floats, name)[1]

    for name, k4_flops, k4_speedup in [(M1, 8.0, 1.50), (M4, 32 / 3, 1.125)]:
        k4, k8 = cycles(DOT_K4, 16, name), cycles(DOT_K8, 32, name)
        assert 32 / k4 == pytest.approx(k4_flops, rel=0.01)  # 16 multiply-adds = 32 FLOPs
        assert 32 / k8 == pytest.approx(12.0, rel=0.01)
        assert k4 / k8 == pytest.approx(k4_speedup, rel=0.01)
    cyclone_k4, cyclone_k8 = cycles(DOT_K4, 16, CYCLONE), cycles(DOT_K8, 32, CYCLONE)
    assert cyclone_k4 / cycles(DOT_K4, 16, M1) - 1 == pytest.approx(1.00, abs=0.02)
    assert cyclone_k4 / cycles(DOT_K4, 16, M4) - 1 == pytest.approx(1.67, abs=0.02)
    assert cyclone_k8 / cycles(DOT_K8, 32, M1) - 1 == pytest.approx(0.50, abs=0.02)


def test_critical_chain_and_port_report():
    steady = analytical.analyze(DOT_K4, loader.get_profile(M1))
    assert len(steady.critical_chain) == 1 and steady.critical_chain[0].startswith("fmla.4s")
    assert steady.dispatch_uops == 9 and steady.instructions == 10
    assert all(0 <= v <= 100 for v in steady.port_utilization.values())
    assert steady.port_utilization["u11"] == pytest.approx(25.0)  # 4 FMLA on 4 pipes every 4 cycles


@pytest.mark.skipif(not driver.find_clang(), reason="clang++ not available")
@needs_apple_sdk
def test_compiled_dot_product_matches_the_fixture():
    source = ("#include <cstddef>\nfloat f(const float* a,const float* b,size_t n){float s=0;"
              "for(size_t i=0;i<n;++i)s+=a[i]*b[i];return s;}")
    for name, cycles in [(M1, 4.0), (M4, 3.0)]:
        profile = loader.get_profile(name)
        loop = parser.hot_loop(parser.parse_asm(driver.compile_kernel(source, profile).asm, profile))
        assert analytical.analyze(loop, profile).cycles_per_iter == pytest.approx(cycles)


# ---- microarchitectural behaviour -------------------------------------------

def test_eor_keeps_a_false_dependency_and_mov_zero_breaks_it():
    profile = loader.get_profile(M1)
    eor = loop_of("mul x0, x0, x1", "eor x0, x0, x0")
    mov = loop_of("mul x0, x0, x1", "mov x0, #0")
    assert analytical.analyze(eor, profile).cycles_per_iter == pytest.approx(4.0)
    assert analytical.analyze(mov, profile).cycles_per_iter <= 1.0
    slow, fast = ooo_sim.simulate(eor, profile), ooo_sim.simulate(mov, profile)
    assert slow.cycles_per_iter == pytest.approx(4.0, rel=0.05)
    assert fast.cycles_per_iter <= 1.05

    renamed = [e for e in fast.events if e["kind"] == "rename" and e["insn"].startswith("mov")]
    assert renamed and all(e["zero_cycle"] == "zero_idiom" for e in renamed)
    assert not any(e["kind"] == "issue" and e["insn"].startswith("mov") for e in fast.events)


def test_shifted_add_is_one_dispatch_uop_and_two_alu_issues():
    profile = loader.get_profile(M1)
    body = [f"add x{n}, x1, x2, lsl #3" for n in range(3, 15)]
    steady = analytical.analyze(loop_of(*body), profile)
    assert steady.dispatch_uops == 13  # 12 adds + the fused subs/b.ne
    assert steady.port_slots == 25
    assert steady.binding_bottleneck == "int_ports"
    assert steady.cycles_per_iter == pytest.approx(25 / 6, rel=0.01)
    assert ooo_sim.simulate(loop_of(*body), profile).cycles_per_iter == pytest.approx(25 / 6, rel=0.05)


def test_madd_accumulator_forwards_in_one_cycle():
    profile = loader.get_profile(M1)
    assert analytical.analyze(loop_of("madd x0, x1, x2, x0"), profile).bounds["precedence"] == pytest.approx(1.0)
    assert analytical.analyze(loop_of("madd x0, x0, x1, x2"), profile).bounds["precedence"] == pytest.approx(3.0)


def test_move_elimination_forwards_through_the_copy():
    chain = loop_of("mul x1, x0, x2", "mov x0, x1")
    assert analytical.analyze(chain, loader.get_profile(M1)).cycles_per_iter == pytest.approx(3.0)


def test_packed_w_registers_give_m4_more_speculative_headroom():
    divides = ["sdiv x1, x1, x2"] * 4  # a long chain that holds up retirement
    narrow = loop_of(*divides, *[f"add w{n % 20 + 3}, w2, w2" for n in range(40)])
    wide = loop_of(*divides, *[f"add x{n % 20 + 3}, x2, x2" for n in range(40)])
    m4 = loader.get_profile(M4)
    w, x = ooo_sim.simulate(narrow, m4), ooo_sim.simulate(wide, m4)
    assert w.max_inflight > x.max_inflight
    assert w.stalls.get("PRF_INT_FULL", 0) < x.stalls["PRF_INT_FULL"]
    assert x.peak_prf["int"] <= 360 and w.peak_prf["int"] <= 360

    m1 = loader.get_profile(M1)  # no packing
    assert ooo_sim.simulate(narrow, m1).max_inflight == ooo_sim.simulate(wide, m1).max_inflight


def test_memory_oracle_hook():
    chase = loop_of("ldr x0, [x0]")
    profile = loader.get_profile(M1)

    class Miss:
        def access(self, **request):
            return MemoryAccess(10, "L2")

    assert ooo_sim.simulate(chase, profile).cycles_per_iter == pytest.approx(3.0)
    assert ooo_sim.simulate(chase, profile, oracle=Miss()).cycles_per_iter == pytest.approx(13.0)


def test_address_writeback_does_not_wait_for_store_data():
    saxpy = loop_of(
        "ldp q1, q2, [x9], #32", "ldp q5, q6, [x10]", "fmla.4s v5, v1, v0[0]", "fmla.4s v6, v2, v0[0]",
        "stp q5, q6, [x10], #32", step=8)
    profile = loader.get_profile(M1)
    steady = analytical.analyze(saxpy, profile)
    assert steady.bounds["precedence"] == pytest.approx(1.0)  # only the pointer and counter updates
    # 64 B read + 32 B written per iteration: 1.5 cycles, blending the 48+16 and 32+32 modes
    assert steady.cycles_per_iter == pytest.approx(1.5, abs=0.01)
    assert steady.binding_bottleneck in ("load_ports", "store_ports")
    assert steady.dispatch_uops == 6  # writeback shares its instruction's slot
    assert ooo_sim.simulate(saxpy, profile).cycles_per_iter == pytest.approx(steady.cycles_per_iter, rel=0.05)


def test_calls_inside_a_loop_are_refused():
    with pytest.raises(UnmodeledInstruction, match="function call"):
        analytical.analyze(loop_of("bl _sinf"), loader.get_profile(M1))


def test_engine_code_names_no_particular_cpu():
    for path in (SIM_DIR / "engine").glob("*.py"):
        if path.name != "compare.py":  # names the reference baseline profile
            assert not re.search(r"apple|firestorm|everest|cyclone", path.read_text(), re.I), path.name


# ---- profiles ---------------------------------------------------------------

def test_phase2_profile_values():
    m1, m3, m4 = (loader.get_profile(n) for n in (M1, M3, M4))
    assert [p["ooo"]["mispredict_penalty_cycles"] for p in (m1, m3, m4)] == [14, 15, 15]
    assert m1["provenance"]["/ooo/mispredict_penalty_cycles"] == "verified"
    assert m4["provenance"]["/ooo/coalesced_groups"] == "estimate"
    assert (m1["ooo"]["load_queue"], m3["ooo"]["load_queue"], m4["ooo"]["load_queue"]) == (130, 150, 180)
    assert m4["memory"]["stlf_rules"]["multi_store_cross_64b_fail_cycles"] == 27
    assert loader.get_profile(CYCLONE)["ooo"]["rob_entries"] == 192


# ---- traces and adapter -----------------------------------------------------

def validate_trace(trace):
    schema = json.loads((SIM_DIR / "schemas" / "sim_trace.schema.json").read_text())
    Draft202012Validator(schema).validate(trace)
    cycles = [e["c"] for e in trace["events"]]
    assert cycles == sorted(cycles)


@pytest.mark.parametrize("name", [M1, M3, M4, CYCLONE])
def test_trace_is_valid_and_complete(name, tmp_path):
    result = ooo_sim.simulate(DOT_K8, loader.get_profile(name), iterations=8)
    trace = result.trace()
    validate_trace(trace)
    report = trace["report"][0]
    assert report["retired"] == 8 * len(DOT_K8.instructions)
    assert sum(row["count"] for row in report["breakdown"]) == report["cycles"]

    path = ooo_sim.write_jsonl(trace, tmp_path / "dot.jsonl")
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert lines[0] == trace["header"] and len(lines) == len(trace["events"]) + 1
    assert (tmp_path / "dot.report.json").exists()


def test_spu_adapter_on_an_m4_trace():
    trace = ooo_sim.simulate(DOT_K8, loader.get_profile(M4)).trace()
    records = [json.loads(line) for line in spu_adapter.to_spu_jsonl(trace).splitlines()]
    header, events = records[0], records[1:]
    # The checks the viewer's parser makes.
    assert header["schema"] == "spu-trace" and header["version"] == 1 and 1 <= header["spes"] <= 8
    assert events and [e["c"] for e in events] == sorted(e["c"] for e in events)
    assert all(isinstance(e["c"], int) and isinstance(e["kind"], str) for e in events)
    assert all(0 <= e["spe"] < header["spes"] and e.get("pipe", 0) in (0, 1) for e in events)

    # The same line patterns as the viewer's parseReport().
    text = spu_adapter.to_spu_report_text(trace)
    assert len(re.findall(r"^SPE (\d+)$", text, re.M)) == header["spes"]
    rows = re.findall(r"^ {4}(.+?)\s+(\d+)\s+[\d.]+%$", text, re.M)
    assert len(rows) == 3 * header["spes"]
    retired = [int(n) for n in re.findall(r"retired instructions\s+(\d+)", text)]
    assert sum(retired) == sum(e["kind"] == "insn_execute" for e in events)

    view = spu_adapter.to_lane_view(trace)
    assert set(view["lanes"]) == {"INT", "LSU", "FP_SIMD"} and len(view["ports"]) == 16
    assert view["lanes"]["LSU"]["issues"] == 8 * 16
    assert view["lanes"]["FP_SIMD"]["issues"] == 8 * 16


# ---- compare ----------------------------------------------------------------

HEAD = "#include <cstddef>\nfloat dot(const float* a, const float* b, size_t n) {\n  float s = 0;\n"
TAIL = "  for (size_t i = 0; i < n; ++i) s += a[i] * b[i];\n  return s;\n}\n"
NAIVE = HEAD + "#pragma clang loop vectorize(disable) interleave(disable)\n" + TAIL
FAST = HEAD + "#pragma clang loop vectorize_width(4) interleave_count(8)\n" + TAIL


@pytest.mark.skipif(not driver.find_clang(), reason="clang++ not available")
@needs_apple_sdk
def test_compare_naive_against_eight_accumulators():
    result = compare(NAIVE, FAST, M1)
    card = result["verification_card"]
    assert card["work_per_iter"]["original"] == 1 and card["work_per_iter"]["optimized"] == 32
    assert result["speedup"] == pytest.approx(24.0, rel=0.02)  # 4 c/elem -> 1/6 c/elem
    assert card["predicted_speedup_range"] == [18, 30]  # +/-25% uncalibrated, 2 significant figures
    assert card["directional_confidence"] == "High"
    assert (card["bottleneck_before"], card["bottleneck_after"]) == ("dependency_chain", "load_ports")
    assert card["functional_status"] == "not_run"
    assert card["cyclone_comparison"]["overprediction_pct_original"] == pytest.approx(100, abs=2)
    assert card["cyclone_comparison"]["overprediction_pct_optimized"] == pytest.approx(50, abs=2)
    assert max(card["model_agreement"].values()) < 5
    validate_trace(result["trace"])


def test_confidence_levels():
    assert [confidence(s) for s in (2.0, 0.5, 1.1, 0.92, 1.02)] == ["High", "High", "Medium", "Medium", "WithinNoise"]


def test_work_per_iteration_refuses_to_guess():
    vectorized = loop_of("fmla.4s v0, v1, v2", step=1)
    with pytest.raises(WorkUnknown, match="no vectorizer remarks"):
        work_per_iteration(vectorized, "")
    remark = "k.cpp:{}:3: remark: vectorized loop (vectorization width: 4, interleaved count: {}) [-Rpass=loop-vectorize]"
    # Several transformed loops no longer refuse: remarks that agree, or that match the hot loop's
    # source lines, are enough. Ones that disagree and match no line fall back to the loop counter.
    both = remark.format(3, 4) + "\n" + remark.format(9, 4)
    assert work_per_iteration(DOT_K4, both) == (16, "compiler remarks")
    disagree = remark.format(3, 4) + "\n" + remark.format(9, 2)
    assert work_per_iteration(DOT_K4, disagree, lines={3}) == (16, "compiler remarks")
    assert work_per_iteration(DOT_K4, disagree) == (16, "loop counter")
    with pytest.raises(WorkUnknown, match="none can be matched"):
        work_per_iteration(loop_of("fmla.4s v0, v1, v2", step=1), disagree)
    # A remark that disagrees with an address-verified counter loses to it: it counts source iterations.
    assert work_per_iteration(DOT_K4, remark.format(3, 2)) == (16, "loop counter")
    with pytest.raises(WorkUnknown, match="steps by 4"):  # no verified counter to prefer
        work_per_iteration(loop_of("fmla.4s v0, v1, v2", step=4), remark.format(3, 2))
    assert work_per_iteration(DOT_K4, remark.format(3, 4)) == (16, "compiler remarks")


def counted_loop(*body, step=4):
    """A loop closed the way Clang closes a manually unrolled one: add, cmp, b.lo."""
    asm = "\n".join(["_f:", "LBB0_1:", *body, "add x0, x17, #3", f"add x17, x17, #{step}",
                     "cmp x0, x14", "b.lo LBB0_1", "ret"])
    return parser.hot_loop(parser.parse_asm(asm))


# Cut down from an `i += 4` aggregate that Clang SLP-vectorized: no loop-vectorize remark exists.
SLP_BODY = ("ldr q2, [x15], #16", "ldr q3, [x16]", "ldpsw x5, x4, [x16], #16",
            "cmgt.4s v3, v3, v0", "and.16b v2, v2, v3")


def test_work_per_iteration_reads_stride_of_slp_vectorized_unrolled_loop():
    assert work_per_iteration(counted_loop(*SLP_BODY), "") == (4, "loop counter")


@pytest.mark.parametrize("body, step, elements", [
    (("ldr q0, [x15], #16", "add.4s v1, v1, v0"), 1, 4),       # counter counts vectors
    (("ldp q0, q1, [x15], #32", "add.4s v2, v0, v1"), 2, 8),   # two vectors, counted as two
    (("ldr q0, [x15, x17]", "add.4s v1, v1, v0"), 16, 4),      # counter is a byte offset
])
def test_work_per_iteration_reads_simd_lane_stride(body, step, elements):
    assert work_per_iteration(counted_loop(*body, step=step), "") == (elements, "SIMD lanes")


@pytest.mark.parametrize("body, step", [
    (("ldr q0, [x15], x3", "add.4s v1, v1, v0"), 4),     # pointer moves by an unknown amount
    (("ldr q0, [x15], #6", "add.4s v1, v1, v0"), 4),     # not a whole number of bytes per element
    (("add.4s v1, v1, v0",), 4),                          # nothing to check the counter against
    (("ldr q0, [x15], #16", "sadalp.2d v1, v0"), 1),     # only a widening consumer: width unknown
    (("ld3.4s { v0, v1, v2 }, [x15], #48", "add.4s v3, v0, v1"), 1),  # interleaved structures
    (("ldr q0, [x15], #16", "ldr q2, [x16], #32", "add.4s v1, v0, v2"), 1),  # accesses disagree
])
def test_work_per_iteration_rejects_untrustworthy_stride(body, step):
    with pytest.raises(WorkUnknown, match="no vectorizer remarks"):
        work_per_iteration(counted_loop(*body, step=step), "")


def asm_loop(*body):
    return parser.hot_loop(parser.parse_asm("\n".join(["_f:", "LBB0_1:", *body, "LBB0_9:", "ret"])))


@pytest.mark.parametrize("body, expected", [
    # Rotated: the test leaves the loop and the back edge is unconditional.
    (("subs x1, x1, #1", "add x12, x12, #24", "b.eq LBB0_9", "ldr w13, [x12]", "b LBB0_1"), (1, "loop counter")),
    (("ldr q0, [x0], #16", "add.4s v1, v1, v0", "add x8, x8, #4", "cmp x8, x2", "b.ls LBB0_1"),
     (4, "loop counter")),
    (("ldr q0, [x0], #16", "cmgt.4s v1, v0, v2", "cmp x0, x8", "b.lo LBB0_1"), (4, "SIMD lanes")),
    (("ldr q0, [x0, x8]", "add.16b v0, v0, v1", "str q0, [x0, x8]", "add x8, x8, #16", "cmp x8, x2",
      "b.lo LBB0_1"), (16, "SIMD lanes")),
    # A pointer used as the counter counts bytes, even beside a wider array.
    (("ldr q0, [x0]", "ldp q1, q2, [x1], #32", "add.4s v3, v0, v0", "add.2d v4, v1, v2", "add x0, x0, #16",
      "cmp x0, x8", "b.lo LBB0_1"), (4, "SIMD lanes")),
])
def test_work_per_iteration_reads_other_loop_shapes(body, expected):
    assert work_per_iteration(asm_loop(*body), "") == expected


def test_an_unroll_remark_does_not_count_the_elements_of_a_simd_loop():
    loop = asm_loop("ldp q0, q1, [x0], #32", "fadd.4s v2, v2, v0", "fadd.4s v3, v3, v1", "subs w9, w9, #2",
                    "b.ne LBB0_1")
    remark = "k.cpp:3:3: remark: unrolled loop by a factor of 2 with run-time trip count [-Rpass=loop-unroll]"
    assert work_per_iteration(loop, remark) == (8, "SIMD lanes")
