"""Oryon phase 2: fetch, branch prediction, macro-fusion and the flat rename/retire unit."""
import pytest

from simulators.engine import model, ooo_sim
from simulators.frontend import aarch64_parser as parser
from simulators.oryon import branch, decode, ifu, reu
from simulators.profiles import loader


@pytest.fixture(scope="module")
def oryon():
    return loader.get_profile("snapdragon-x-elite")


def tagged(lines, profile):
    instructions = [parser.decode_instruction(line) for line in lines]
    decode.tag(instructions, profile)
    return instructions


def study(lines, profile, iterations=16):
    return reu.simulate_loop(tagged(lines, profile), profile, iterations=iterations)


# ---- flat ROB and register files --------------------------------------------

def test_rob_saturates_at_680_without_coalescing(oryon):
    assert oryon["ooo"]["rob_model"] == "flat"
    body = ["fdiv d0, d0, d1"] * 12 + ["nop"] * 900  # 120 cycles at the head of the ROB
    result = study(body, oryon, iterations=4).sim
    assert result.max_inflight == 680
    assert result.stalls["ROB_FULL"] > 0


def test_register_file_sizes(oryon):
    ooo = oryon["ooo"]
    assert (ooo["prf_int_64"], ooo["prf_fp_vec"], ooo["prf_flags"]) == (400, 400, 124)
    result = study(["fdiv d0, d0, d1"] * 12 + ["add x1, x2, x3"] * 500, oryon, iterations=4).sim
    assert result.peak_prf["int"] == 400 and result.stalls["PRF_INT_FULL"] > 0


# ---- rename elimination -----------------------------------------------------

@pytest.mark.parametrize("body,ipc,kind", [
    ([f"mov x{n}, x{n + 8}" for n in range(8)] * 3, 8.0, "move_elim"),
    ([f"mov v{n}.16b, v{n + 8}.16b" for n in range(8)] * 3, 8.0, "move_elim"),
    ([f"mov x{n}, #0" for n in range(24)], 6.0, None),
    ([f"movi v{n}.16b, #0" for n in range(24)], 4.0, None),
    (["eor x0, x0, x0"] * 24, 1.0, None),
    (["sub x0, x0, x0"] * 24, 1.0, None),
    (["eor v0.16b, v0.16b, v0.16b"] * 24, 0.5, None),
], ids=["mov-x", "mov-v", "mov-zero", "movi-zero", "eor-x", "sub-x", "eor-v"])
def test_rename_elimination(oryon, body, ipc, kind):
    assert {i.zero_cycle for i in tagged(body, oryon)} == {kind}
    assert study(body, oryon).sim.ipc == pytest.approx(ipc, rel=0.02)


def test_32_bit_move_is_not_eliminated(oryon):
    assert tagged(["mov w0, w1"], oryon)[0].zero_cycle is None


# ---- macro-fusion -----------------------------------------------------------

@pytest.mark.parametrize("pair", [
    ["adrp x8, .LCPI0_0", "add x8, x8, :lo12:.LCPI0_0"],
    ["adrp x8, table", "add x9, x8, #16"],
    ["adrp x8, .LCPI0_0", "ldr q0, [x8, :lo12:.LCPI0_0]"],
    ["adr x8, table", "ldr x1, [x8]"],
    ["adrp x8, table", "str w1, [x8, #8]"],
    ["aese v0.16b, v1.16b", "aesmc v0.16b, v0.16b"],
    ["aesd v0.16b, v1.16b", "aesimc v0.16b, v0.16b"],
    ["aese v0.16b, v1.16b", "eor v2.16b, v0.16b, v3.16b"],
    ["pmull v0.1q, v1.1d, v2.1d", "eor v0.16b, v0.16b, v3.16b"],
])
def test_fused_pairs_take_one_uop(oryon, pair):
    instructions = tagged(pair, oryon)
    assert parser.count_dispatch_uops(instructions) == 1
    assert len(model.build_uops(instructions, oryon)) == 1


@pytest.mark.parametrize("pair", [
    ["cmp x0, x1", "b.ne .L"],
    ["subs x0, x0, #1", "b.ne .L"],
    ["adds x0, x0, #1", "b.lo .L"],
    ["sub x0, x0, #1", "cbnz x0, .L"],
    ["adrp x8, table", "add x9, x8, x10"],
    ["adrp x8, table", "add w9, w8, #1"],
    ["adrp x8, table", "add x9, x10, #1"],
    ["adrp x8, table", "ldr x1, [x8, x2]"],
    ["adrp x8, table", "ldr x1, [x8], #8"],
    ["adrp x8, table", "ldur x1, [x8, #-8]"],
    ["adrp x8, table", "str x8, [x9]"],
    ["aese v0.16b, v1.16b", "aesimc v0.16b, v0.16b"],
    ["aese v0.16b, v1.16b", "aesmc v2.16b, v0.16b"],
    ["aese v0.16b, v1.16b", "eor v2.16b, v3.16b, v4.16b"],
    ["pmull v0.1q, v1.1d, v2.1d", "eor v2.8b, v0.8b, v3.8b"],
])
def test_other_pairs_do_not_fuse(oryon, pair):
    assert parser.count_dispatch_uops(tagged(pair, oryon)) == 2


@pytest.mark.parametrize("access,load,size", [("ldr q0, [x8]", True, 16), ("str x1, [x8]", False, 8)])
def test_fused_address_pair_still_accesses_memory(oryon, access, load, size):
    uop, = model.build_uops(tagged(["adrp x8, table", access], oryon), oryon)
    assert (uop.is_load, uop.is_store) == (load, not load)
    assert (uop.read_bytes, uop.write_bytes) == ((size, 0) if load else (0, size))


def test_parse_applies_oryon_tags_to_compiler_output(oryon):
    asm = "f:\n\tadrp x8, t\n\tldr q0, [x8, :lo12:t]\n\tmov x1, #0\n\tcmp x0, x1\n\tb.ne f\n"
    instructions = [i for block in decode.parse(asm, oryon) for i in block.instructions]
    assert instructions[0].fusion_group == instructions[1].fusion_group is not None
    assert [i.fusion_group for i in instructions[2:]] == [None] * 3 and instructions[2].zero_cycle is None


# ---- fetch ------------------------------------------------------------------

def straight(start, count):
    return [ifu.Fetch(start + 4 * k) for k in range(count)]


def warmed(profile, stream):
    unit = ifu.FetchUnit(profile)
    unit.run(stream)
    unit.reset_stats()
    return unit.run(stream)


def jump_after(start, count, to):
    """`count` instructions from `start`, the last a taken jump."""
    return straight(start, count - 1) + [ifu.Fetch(start + 4 * (count - 1), "direct", True, to)]


@pytest.mark.parametrize("start,splits,cycles", [(0x1FE0, 1, 2), (0x1000, 0, 1), (0x1FC0, 0, 1)])
def test_window_across_a_4k_page_takes_two_cycles(oryon, start, splits, cycles):
    unit = ifu.FetchUnit(oryon)
    for item in jump_after(start, 16, start) * 2:  # fill L1I and the BTB
        unit.step(item)
    unit.reset_stats()
    assert sum(unit.step(item).cycles for item in jump_after(start, 16, start)) == cycles
    assert unit.stats.page_splits == splits


@pytest.mark.parametrize("kib,ipc", [(64, 8.0), (192, 8.0), (256, 2.0)])
def test_l1i_spill_ceiling(oryon, kib, ipc):
    stats = warmed(oryon, straight(0, kib * 1024 // 4))
    assert stats.ipc == pytest.approx(ipc, rel=0.01)
    assert bool(stats.l1i_misses) == (kib > 192)


def test_itlb_misses_are_counted(oryon):
    pages = [ifu.Fetch(0x1000 * n, "direct", True, 0x1000 * (n + 1)) for n in range(300)]
    assert warmed(oryon, pages).itlb_misses > 0
    assert warmed(oryon, pages[:200]).itlb_misses == 0


# ---- BTB --------------------------------------------------------------------

def ring(addresses):
    """Unconditional branches that jump to each other in turn."""
    return [ifu.Fetch(a, "direct", True, addresses[(n + 1) % len(addresses)]) for n, a in enumerate(addresses)]


@pytest.mark.parametrize("ways,cpi", [(1, 1.0), (2, 1.0), (3, 3.0)])
def test_btb_hit_and_set_collision(oryon, ways, cpi):
    stream = ring([0x10000 + 0x1000 * n for n in range(ways)]) * 200  # 4 KB apart: one set
    stats = warmed(oryon, stream)
    assert stats.cycles / stats.instructions == pytest.approx(cpi, rel=0.02)
    assert bool(stats.decode_redirects) == (ways > 2)


# ---- return stack -----------------------------------------------------------

def call_chain(depth):
    """`depth` nested calls, then all the returns."""
    stream = [ifu.Fetch(0x10000 + 0x100 * n, "call", True, 0x10000 + 0x100 * (n + 1)) for n in range(depth)]
    stream += [ifu.Fetch(0x10000 + 0x100 * (n + 1) + 8, "return", True, 0x10000 + 0x100 * n + 4)
               for n in reversed(range(depth))]
    return stream


@pytest.mark.parametrize("depth,mispredicts", [(1, 0), (49, 0), (50, 0), (51, 1), (60, 10)])
def test_return_stack_cliff(oryon, depth, mispredicts):
    assert warmed(oryon, call_chain(depth)).mispredicts == mispredicts


def test_a_mispredict_costs_13_cycles(oryon):
    chain = call_chain(51) + [ifu.Fetch(0x10004)]  # the last return is the one that was overwritten
    unit = ifu.FetchUnit(oryon)
    for item in chain * 2:
        unit.step(item)
    delays = [unit.step(item) for item in chain]
    assert [(d.cycles, d.flush) for d in delays if d.flush] == [(14, True)]  # one window cycle + 13
    assert delays[-1].flush


# ---- history and direction --------------------------------------------------

def test_path_history_update(oryon):
    history = branch.PathHistory(oryon["oryon_ext"]["frontend"]["phr"])
    history.update(0x1234, 0xABCD0)
    history.update(0x5678, 0xFFFFFFFC)
    assert history.phrt == ((0xABCD0 >> 2) << 1) ^ 0x3FFFFFFF
    assert history.phrb == (((0x1234 >> 2) & 0xF) << 1) ^ ((0x5678 >> 2) & 0xF)
    for _ in range(200):
        history.update(0x1234, 0xFFFFFFFC)
    assert history.phrt < 1 << 100 and history.phrb < 1 << 32


def test_tage_geometry_is_40k_entries(oryon):
    tables = oryon["oryon_ext"]["frontend"]["tage"]["tables"]
    assert len(tables) == 6 and sum(t["ways"] << t["index_bits"] for t in tables) == 40960


def loop_with_pattern(pattern, repeats):
    """A conditional branch following `pattern`, then the jump that closes the loop."""
    stream = []
    for n in range(repeats):
        taken = bool(pattern[n % len(pattern)])
        stream.append(ifu.Fetch(0x2000, "cond", taken, 0x2100 if taken else 0x2004))
        stream.append(ifu.Fetch(0x2100 if taken else 0x2004, "direct", True, 0x2000))
    return stream


@pytest.mark.parametrize("pattern", [(1,), (0,), (1, 0), (1, 1, 1, 0), (1, 1, 0, 1, 0, 0, 0)])
def test_tage_learns_periodic_branches(oryon, pattern):
    unit = ifu.FetchUnit(oryon)
    unit.run(loop_with_pattern(pattern, 600))
    unit.reset_stats()
    assert unit.run(loop_with_pattern(pattern, 700)).mispredicts <= 7


def test_indirect_branch(oryon):
    unit = branch.BranchUnit(oryon)
    outcomes = [unit.resolve(0x3000, "indirect", True, 0x4000) for _ in range(200)]
    assert outcomes[0] == branch.MISPREDICT and set(outcomes[1:]) == {branch.HIT}


@pytest.mark.parametrize("mnemonic,kind", [
    ("b", "direct"), ("b.ne", "cond"), ("cbz", "cond"), ("bl", "call"), ("blr", "indirect_call"),
    ("br", "indirect"), ("ret", "return"),
])
def test_branch_kinds(mnemonic, kind):
    assert branch.kind_of(mnemonic) == kind


# ---- front end driving the core ---------------------------------------------

def test_study_is_labelled_and_a_taken_branch_ends_the_window(oryon):
    result = study(["add x0, x0, #1", "b .L"], oryon, iterations=64)
    assert "not a prediction" in result.label and result.sim.unmodeled == reu.UNMODELED
    assert result.sim.cycles_per_iter == pytest.approx(1.0, rel=0.05)


def test_btb_collision_slows_the_core(oryon):
    unit_gate = reu._Gate([ifu.Delay(3)] * 64, 13)  # 1 window + 2 redirect
    body = tagged(["b .L"], oryon)
    slow = ooo_sim.simulate(body, oryon, iterations=64, fetch_gate=unit_gate)
    assert slow.cycles_per_iter == pytest.approx(3.0, rel=0.05)


def test_mispredict_waits_for_the_branch_to_resolve(oryon):
    body = tagged(["fdiv d0, d0, d1", "fcmp d0, d2", "b.eq .L", "add x0, x0, #1"], oryon)
    delays = [ifu.Delay(1), ifu.Delay(0), ifu.Delay(0), ifu.Delay(14, flush=True)]
    result = ooo_sim.simulate(body, oryon, iterations=2, fetch_gate=reu._Gate(delays * 2, 13))
    issued = {e["seq"]: e["c"] for e in result.events if e["kind"] == "issue"}
    fetched = {e["seq"]: e["c"] for e in result.events if e["kind"] == "fetch"}
    assert fetched[3] >= issued[2] + 1 + 14


def test_no_gate_leaves_other_processors_unchanged():
    m4 = loader.get_profile("apple-m4")
    body = [parser.decode_instruction(line) for line in
            ["ldr q1, [x0], #16", "fmla v0.4s, v1.4s, v2.4s", "subs x1, x1, #1", "b.ne .L"]]
    parser.tag_fusion(body)
    plain = ooo_sim.simulate(body, m4, iterations=16)
    open_gate = ooo_sim.simulate(body, m4, iterations=16, fetch_gate=lambda *_: True)
    assert (plain.cycles, plain.events) == (open_gate.cycles, open_gate.events)
