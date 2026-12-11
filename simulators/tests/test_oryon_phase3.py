"""Oryon phase 3: the 16-port back end, reservation stations, load/store queues and instruction timings."""
import pytest

from simulators.engine import compare, model, ooo_sim
from simulators.frontend import aarch64_parser as parser
from simulators.frontend import compiler_driver as driver
from simulators.oryon import decode, reu, schedule
from simulators.oryon.backend import OryonBackEnd
from simulators.oryon.scripts import mca_side_by_side as side
from simulators.oryon.scripts.extract_oryon_sched import resolve
from simulators.profiles import loader

needs_mca = pytest.mark.skipif(not driver.find_llvm_mca(), reason="llvm-mca not available")


@pytest.fixture(scope="module")
def oryon():
    return loader.get_profile("snapdragon-x-elite")


def tagged(lines, profile):
    instructions = [parser.decode_instruction(line) for line in lines]
    decode.tag(instructions, profile)
    return instructions


def core(lines, profile, iterations=64):
    """The back end alone: an ideal front end."""
    back_end = OryonBackEnd(profile)
    result = ooo_sim.simulate(tagged(lines, profile), profile, iterations=iterations, backend=back_end)
    return result, back_end


def used(result):
    return {port for port, busy in result.port_busy.items() if busy}


def ports(*numbers):
    return {f"p{n}" for n in numbers}


def uops(line, profile):
    return OryonBackEnd(profile).expand(model.build_uops(tagged([line], profile), profile))


# ---- scalar and flag ports --------------------------------------------------

def test_independent_add_sustains_six_per_cycle(oryon):
    result, _ = core([f"add x{k}, x20, x21" for k in range(12)], oryon)
    assert result.ipc == pytest.approx(6.0, rel=0.02)
    assert used(result) == ports(0, 1, 2, 3, 4, 5)


@pytest.mark.parametrize("line", ["adds x{k}, x20, x21", "csel x{k}, x20, x21, eq"])
def test_flag_ops_cap_at_four_per_cycle(oryon, line):
    result, _ = core([line.format(k=k) for k in range(8)], oryon)
    assert result.ipc == pytest.approx(4.0, rel=0.02)
    assert used(result) == ports(0, 1, 2, 3)


@pytest.mark.parametrize("line,per_cycle,expected", [
    ("cbz x20, .L", 2.0, ports(0, 1)),
    ("adr x{k}, .L", 2.0, ports(0, 1)),
    ("br x20", 1.0, ports(0)),
    ("ret", 1.0, ports(0)),
    ("crc32x w{k}, w20, x21", 1.0, ports(2)),
    ("pacia x{k}, x20", 1.0, ports(2)),
    ("sdiv x{k}, x20, x21", 1 / 9, ports(2)),
    ("udiv w{k}, w20, w21", 1 / 7, ports(2)),
    ("mul x{k}, x20, x21", 2.0, ports(4, 5)),
    ("smulh x{k}, x20, x21", 2.0, ports(4, 5)),
])
def test_restricted_ports(oryon, line, per_cycle, expected):
    result, _ = core([line.format(k=k) for k in range(8)], oryon)
    assert result.ipc == pytest.approx(per_cycle, rel=0.03)
    assert used(result) == expected


@pytest.mark.parametrize("line,per_cycle,expected", [
    ("frecpe v{k}.4s, v20.4s", 1.0, ports(12)),
    ("frsqrte v{k}.4s, v20.4s", 1.0, ports(12)),
    ("fcmp s20, s21", 2.0, ports(12, 13)),
    ("sha256h q{k}, q20, v21.4s", 0.25, ports(14)),
    ("fdiv d{k}, d20, d21", 1 / 9, ports(15)),
    ("fdiv s{k}, s20, s21", 1 / 7, ports(15)),
    ("fsqrt d{k}, d20", 1 / 13, ports(15)),
    ("fmla v{k}.4s, v20.4s, v21.4s", 4.0, ports(12, 13, 14, 15)),
])
def test_vector_ports(oryon, line, per_cycle, expected):
    result, _ = core([line.format(k=k) for k in range(16)], oryon)
    assert result.ipc == pytest.approx(per_cycle, rel=0.03)
    assert used(result) == expected


@pytest.mark.parametrize("line,latency", [
    ("add x0, x0, x1", 1), ("add x0, x0, x1, lsl #3", 2), ("mul x0, x0, x1", 3), ("crc32x w0, w0, x1", 3),
    ("pacia x0, x1", 7), ("add v0.4s, v0.4s, v1.4s", 2), ("mul v0.4s, v0.4s, v1.4s", 3),
    ("aese v0.16b, v1.16b", 3), ("fmul v0.4s, v0.4s, v1.4s", 4), ("fmul s0, s0, s1", 4),
    ("fadd s0, s0, s1", 3), ("ldr x0, [x0]", 3), ("ldadd x0, x0, [x1]", 5),
])
def test_dependent_chain_latency(oryon, line, latency):
    result, _ = core([line], oryon)
    assert result.cycles_per_iter == pytest.approx(latency, rel=0.02)


@pytest.mark.parametrize("load,consumer,latency", [
    ("ldr x1, [x0]", "add x2, x1, x3", 4),
    ("ldr q1, [x0]", "add v2.4s, v1.4s, v3.4s", 5),
])
def test_ideal_load_to_use(oryon, load, consumer, latency):
    result, _ = core([load, consumer], oryon, iterations=2)
    issued = {e["seq"]: e["c"] for e in result.events if e["kind"] == "issue"}
    assert issued[1] - issued[0] == latency


# ---- reservation stations and load/store queues -----------------------------

@pytest.mark.parametrize("head,filler,count,pool,cause,size", [
    ("udiv x1, x1, x2", "add x3, x1, x4", 200, "ixu", "RS_IXU_FULL", 120),
    ("fsqrt d1, d1", "fadd v3.2d, v1.2d, v4.2d", 260, "vxu", "RS_VXU_FULL", 192),
    ("udiv x1, x1, x2", "ldr x3, [x1]", 120, "lsu", "RS_LSU_FULL", 64),
])
def test_reservation_station_fills_before_the_rob(oryon, head, filler, count, pool, cause, size):
    result, back_end = core([head] + [filler] * count, oryon, iterations=4)
    assert back_end.peak[pool] == size
    assert result.stalls[cause] > 0 and "ROB_FULL" not in result.stalls
    assert result.max_inflight < 680


@pytest.mark.parametrize("filler,queue,cause,size", [
    ("ldr x3, [x4]", "ldq", "LDQ_FULL", 192),
    ("str x3, [x4]", "stq", "STQ_FULL", 56),
])
def test_load_and_store_queues_fill_independently(oryon, filler, queue, cause, size):
    result, back_end = core(["fsqrt d1, d1"] * 8 + [filler] * 300, oryon, iterations=2)
    assert back_end.peak[queue] == size
    other = ({"LDQ_FULL", "STQ_FULL"} - {cause}).pop()
    assert result.stalls[cause] > 0 and other not in result.stalls and "ROB_FULL" not in result.stalls


def test_pool_sizes_add_up_to_the_micro_op_buffer(oryon):
    spec = oryon["oryon_ext"]["backend"]
    assert sum(len(p["pipes"]) * p["entries_per_pipe"] for p in spec["pools"]) == spec["micro_op_buffer"] == 376
    assert (spec["issue_width"], oryon["ooo"]["load_queue"], oryon["ooo"]["store_queue"]) == (14, 192, 56)


# ---- mixed loads and stores -------------------------------------------------

def mixed(loads, stores):
    return ([f"ldr q{k}, [x0, #{16 * k}]" for k in range(loads)]
            + [f"str q{16 + k}, [x1, #{16 * k}]" for k in range(stores)])


@pytest.mark.parametrize("loads,stores,cycles", [
    (4, 0, 1.0), (5, 0, 1.25), (3, 1, 1.0), (2, 2, 1.0), (2, 1, 0.75), (1, 2, 1.0), (0, 2, 1.0), (0, 3, 1.5),
])
def test_load_store_throughput(oryon, loads, stores, cycles):
    result, _ = core(mixed(loads, stores), oryon)
    assert result.cycles_per_iter == pytest.approx(cycles, rel=0.03)


def test_post_indexed_store_takes_an_integer_uop(oryon):
    result, _ = core(["str q0, [x1], #16"], oryon)
    assert used(result) & ports(0, 1, 2, 3, 4, 5) and used(result) & ports(10, 11)


SAXPY = """void saxpy(float a, const float* __restrict__ x, float* __restrict__ y, long n) {
  for (long i = 0; i < n; ++i) y[i] = a * x[i] + y[i];
}"""


def test_compiled_saxpy_is_bandwidth_bound(oryon):
    try:
        asm = driver.compile_kernel(SAXPY, oryon).asm
    except driver.CompileError as error:
        pytest.skip(f"no oryon-1 toolchain: {error}")
    loop = parser.hot_loop(decode.parse(asm, oryon))
    body = OryonBackEnd(oryon).expand(model.build_uops(loop.instructions, oryon))
    bound = max(sum(u.read_bytes for u in body) / 64, sum(u.write_bytes for u in body) / 32,
                sum(u.is_load or u.is_store for u in body) / 4, sum(u.slots for u in body) / 8)
    result = reu.simulate_loop(loop, oryon, iterations=64).sim
    assert result.cycles_per_iter == pytest.approx(bound, rel=0.10)


# ---- structure loads, cross-domain moves and atomics ------------------------

@pytest.mark.parametrize("line,count", [
    ("ld4 {v0.4s, v1.4s, v2.4s, v3.4s}, [x0]", 10), ("st4 {v0.4s, v1.4s, v2.4s, v3.4s}, [x0]", 10),
    ("ld4 {v0.2d, v1.2d, v2.2d, v3.2d}, [x0]", 8), ("st4 {v0.2d, v1.2d, v2.2d, v3.2d}, [x0]", 8),
    ("ld4 {v0.8b, v1.8b, v2.8b, v3.8b}, [x0]", 6), ("st3 {v0.4s, v1.4s, v2.4s}, [x0]", 6),
    ("ld3 {v0.4s, v1.4s, v2.4s}, [x0]", 6), ("ld3 {v0.2s, v1.2s, v2.2s}, [x0]", 5),
])
def test_structure_access_cracks(oryon, line, count):
    parts = uops(line, oryon)
    assert len(parts) == count
    assert sum(u.slots for u in parts) == count and sum(not u.cracked for u in parts) == 1
    total = parts[0].instructions[0].access_bytes
    assert sum(u.read_bytes + u.write_bytes for u in parts) == total
    assert parts[-1].after == count - 1 and parts[-1].dsts == parts[0].instructions[0].dst_regs


def test_cross_domain_moves_take_both_sides(oryon):
    result, _ = core(["fmov w0, s20"] * 4, oryon)
    assert used(result) == ports(4, 5, 12, 13)
    chain, _ = core(["fcvtzs w0, s0", "scvtf s0, w0"], oryon)
    assert chain.cycles_per_iter == pytest.approx(6 + 7, rel=0.02)
    assert len(uops("fcvtzs w0, s0", oryon)) == 2


def test_atomic_holds_a_load_and_a_store_entry(oryon):
    parts = uops("ldaddal w2, w3, [x1]", oryon)
    assert [(u.is_load, u.is_store) for u in parts] == [(True, False), (False, True)]
    assert parts[-1].dsts == ["x3"] and parts[0].srcs == ["x2", "x1"]


# ---- the schedule table -----------------------------------------------------

@pytest.mark.parametrize("line,source", [
    ("add x0, x1, x2", "derived"), ("add x0, x1, x2, lsl #3", "derived"), ("ldr x0, [x1]", "quirk"),
    ("fcvtzs v0.4s, v1.4s", "quirk"), ("nop", "quirk"), ("sdiv x0, x1, x2", "spec"),
    ("fadd s0, s1, s2", "estimate"), ("swp x0, x1, [x2]", "estimate"),
    ("sdot v0.4s, v1.16b, v2.16b", "derived"), ("udot v0.4s, v1.16b, v2.16b", "derived"),
    ("smmla v0.4s, v1.16b, v2.16b", "derived"), ("bfmmla v0.4s, v1.8h, v2.8h", "derived"),
    ("blraa x0, x1", "derived"),
])
def test_timing_provenance(oryon, line, source):
    timing = schedule.timing(tagged([line], oryon)[0])
    assert timing.source == source
    if source == "derived":
        write = resolve(schedule.table(), timing.opcode)
        assert (timing.latency, timing.uops) == (write["latency"], write["num_micro_ops"])


@pytest.mark.parametrize("line", ["ldar x0, [x1]", "stlr x0, [x1]", "paciasp"])
def test_uncovered_and_implicit_forms_still_run(oryon, line):
    result, _ = core([line], oryon)
    assert result.cycles > 0


def test_every_override_says_what_it_replaces():
    for entry in schedule.overrides():
        assert entry["source"] in ("quirk", "spec", "estimate")
        assert entry["reason"] and entry["llvm"]


def test_forms_llvm_mca_rejects_are_timed(oryon):
    result, _ = core(["ldr x0, [x1]", "fcvtzs v0.4s, v1.4s", "nop"], oryon)
    assert result.ipc == pytest.approx(8.0, rel=0.03)


# ---- five microkernels against llvm-mca -------------------------------------

def cycles(name):
    return side.study(side.KERNELS[name]).sim.cycles_per_iter


def mca(name):
    return side.llvm_mca(side.KERNELS[name])


def test_scalar_add_kernel():
    assert cycles("add x12") == pytest.approx(2.0, rel=0.02)


@pytest.mark.parametrize("name,fmla_per_cycle", [("fmla 4 acc", 1), ("fmla 8 acc", 2), ("fmla 16 acc", 4)])
def test_fmla_accumulators(name, fmla_per_cycle):
    measured = cycles(name)
    count = sum(line.startswith("fmla") for line in side.KERNELS[name])
    assert measured == pytest.approx(4.0, rel=0.02)
    assert count / measured == pytest.approx(fmla_per_cycle, rel=0.02)


def test_structure_cracking_against_soa():
    aos, soa = cycles("ld4/st4 AoS 64B"), cycles("ldp/stp SoA 64B")
    assert aos == pytest.approx(5.0, rel=0.03)  # 20 uops on 4 address pipes
    assert soa == pytest.approx(2.0, rel=0.03)  # 64 B stored at 32 B per cycle


def test_vector_to_integer_moves_steal_multiplier_pipes():
    assert cycles("mul x4") == pytest.approx(2.0, rel=0.02)
    assert cycles("mul x4 + fcvtzs x2") == pytest.approx(3.0, rel=0.03)


def test_multiply_high_beats_divide():
    divide, multiply = cycles("sdiv x4"), cycles("smulh+asr x4")
    assert divide == pytest.approx(36.0, rel=0.02) and divide / multiply >= 4


@needs_mca
def test_llvm_mca_agrees_where_nothing_is_overridden():
    for name in ("fmla 4 acc", "fmla 8 acc", "fmla 16 acc", "ld4/st4 AoS 64B", "mul x4", "smulh+asr x4"):
        assert cycles(name) == pytest.approx(mca(name), rel=0.10), name


@needs_mca
def test_llvm_mca_differs_where_we_override_it():
    assert mca("add x12") > 2 * cycles("add x12")  # it costs register `add` as a shifted one
    assert mca("sdiv x4") < cycles("sdiv x4") / 3  # it pipelines the divider
    assert mca("ldp/stp SoA 64B") < mca("ld4/st4 AoS 64B")  # same direction, no store-data limit


# ---- guards -----------------------------------------------------------------

def test_no_backend_leaves_other_processors_unchanged():
    m4 = loader.get_profile("apple-m4")
    body = [parser.decode_instruction(line) for line in
            ["ldr q1, [x0], #16", "fmla v0.4s, v1.4s, v2.4s", "str q1, [x2]", "subs x1, x1, #1", "b.ne .L"]]
    parser.tag_fusion(body)
    result = ooo_sim.simulate(body, m4, iterations=16)
    assert not any(u.cracked or u.after for u in model.build_uops(body, m4))
    assert not {"LDQ_FULL", "STQ_FULL", "ISSUE_WIDTH"} & set(result.stalls)


def test_oryon_is_still_hidden_and_refused(oryon):
    assert oryon["id"] not in loader.list_profiles()
    with pytest.raises(compare.UnmodeledProcessor):
        compare.profile_at(oryon["id"])
