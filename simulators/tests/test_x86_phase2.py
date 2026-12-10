"""x86-64 phase 2: Skylake assembly parser, analytical bounds and pipeline tracer."""
import json
import random
from fractions import Fraction
from functools import lru_cache
from itertools import permutations
from pathlib import Path
from types import SimpleNamespace

import pytest
from jsonschema import Draft202012Validator

from simulators.x86 import asm_parser, facile_engine, profile_loader, uica_tracer, uops_db, x86_compiler

pytestmark = pytest.mark.skipif(
    not (x86_compiler.find_clang() and x86_compiler.find_llvm_tool("llvm-mc")
         and x86_compiler.find_llvm_tool("llvm-objdump")),
    reason="needs clang++, llvm-mc and llvm-objdump")

TRACE_SCHEMA = Path(__file__).resolve().parents[1] / "schemas" / "sim_trace.schema.json"


@lru_cache(maxsize=1)
def skylake():
    return profile_loader.get_profile("intel_skylake")


def hand(body):
    """A loop from hand-written Intel assembly; the body branches back to .LBB0_1."""
    asm = f".intel_syntax noprefix\nkernel:\n.LBB0_1:\n{body}\n"
    return asm_parser.hot_loop(asm_parser.parse(asm, skylake()), skylake())


def compiled(source):
    result = x86_compiler.compile_kernel(source, skylake(), syntax="intel")
    return asm_parser.hot_loop(asm_parser.parse(result.asm, skylake()), skylake())


def instruction(line):
    out = asm_parser.parse_instruction(line)
    uops_db.annotate(out, skylake())
    return out


def units_of(loop):
    return uops_db.build_units(loop.instructions, skylake())


def analyze(loop):
    return facile_engine.analyze(loop, skylake())


def simulate(loop, **kwargs):
    return uica_tracer.simulate(loop, skylake(), **kwargs)


# ---- parser -----------------------------------------------------------------

def test_operand_kinds_and_widths():
    i = instruction("vfmadd231pd ymm0, ymm1, ymmword ptr [rdi + 8*rcx + 32] # comment")
    assert [(o.kind, o.width) for o in i.operands] == [("YMM", 256), ("YMM", 256), ("MEM", 256)]
    assert i.record["string"] == "VFMADD231PD (YMM, YMM, M256)" and not i.fallback
    assert i.is_load and not i.is_store
    assert (i.mem.base, i.mem.index, i.mem.scale, i.mem.disp) == ("rdi", "rcx", 8, 32)
    assert [o.kind for o in instruction("add r8d, 5").operands] == ["R32", "IMM"]


@pytest.mark.parametrize("address, mode", [
    ("[rsi]", "base_only"), ("[rsi - 8]", "base_disp"), ("[rsi + rax*8]", "sib_indexed"),
    ("[8*rax + 16]", "sib_indexed"), ("[rsi + rax]", "sib_indexed"), ("[rip + .LCPI0_0]", "rip_relative"),
])
def test_addressing_modes(address, mode):
    assert instruction(f"vmovupd ymm0, ymmword ptr {address}").mem.mode == mode


def test_register_aliasing_and_flags():
    i = instruction("add eax, ebx")
    assert set(i.reads) == {"rax", "rbx"} and set(i.writes) == {"rax", "flags"}
    i = instruction("vaddpd xmm1, xmm2, xmm3")
    assert i.writes == ["zmm1"] and i.reads == ["zmm2", "zmm3"]
    assert "rax" in instruction("mov al, bl").reads  # a partial write keeps the rest
    assert "rax" not in instruction("mov eax, ebx").reads
    load = instruction("mov eax, dword ptr [rbx + rcx*4]")
    assert load.addr_regs == ["rbx", "rcx"] and load.writes == ["rax"]
    assert instruction("jb .LBB0_1").reads == ["flags"]
    store = instruction("vmovupd ymmword ptr [rdi], ymm2")
    assert store.is_store and not store.is_load and not store.writes


def test_lock_and_lcp_prefixes():
    locked = instruction("lock add dword ptr [rdi], 1")
    assert locked.prefixes == ("lock",) and locked.record["string"] == "ADD_LOCK (M32, I8)"
    wide, narrow = hand("add ax, 4660\nadd cx, 5\njmp .LBB0_1").instructions[:2]
    assert wide.lcp and 0x66 in wide.encoding and not narrow.lcp


def test_missing_variant_falls_back_to_the_profile_class():
    i = instruction("vpternlogd zmm0, zmm1, zmm2, 202")  # no AVX-512 on client Skylake
    assert i.fallback and i.record["string"] == "fallback:simd_logic"
    assert i.writes == ["zmm0"]
    loop = hand("vpternlogd zmm0, zmm1, zmm2, 202\nadd rax, 1\ncmp rax, rdx\njb .LBB0_1")
    assert any("vpternlogd" in note for note in analyze(loop).unmodeled)


def test_att_syntax_is_rejected():
    result = x86_compiler.compile_kernel("long f(long a, long b) { return a + b; }", skylake())
    with pytest.raises(asm_parser.UnsupportedSyntax):
        asm_parser.parse(result.asm, skylake())
    with pytest.raises(asm_parser.UnsupportedSyntax):
        asm_parser.parse_instruction("addq %rax, %rbx")


def test_calls_and_other_cores_are_refused():
    with pytest.raises(uops_db.UnmodeledInstruction):
        analyze(hand("call f\nadd rax, 1\ncmp rax, rdx\njb .LBB0_1"))
    with pytest.raises(uops_db.UnmodeledInstruction):
        facile_engine.analyze(hand("add rax, 1\njb .LBB0_1"), profile_loader.get_profile("amd_zen5"))


# ---- indexed unlamination ---------------------------------------------------

# vpermd writes the accumulator first, so no FMA chain is carried between iterations.
# (With self-accumulating FMAs the 4-cycle chain would hide the issue bound.)
POINTER = """vpermd ymm0, ymm3, ymm5
vfmadd231pd ymm0, ymm1, ymmword ptr [rsi]
vfmadd231pd ymm0, ymm1, ymmword ptr [rsi + 32]
add rsi, 64
cmp rsi, rdx
jb .LBB0_1"""
INDEXED = """vpermd ymm0, ymm3, ymm5
vfmadd231pd ymm0, ymm1, ymmword ptr [rsi + rax*8]
vfmadd231pd ymm0, ymm1, ymmword ptr [rsi + rax*8 + 32]
add rax, 8
cmp rax, rdx
jb .LBB0_1"""


@pytest.mark.parametrize("body, slots, cycles", [(POINTER, 5, 1.25), (INDEXED, 7, 1.75)])
def test_indexed_addressing_unlaminates(body, slots, cycles):
    loop = hand(body)
    result = analyze(loop)
    assert result.dispatch_uops == slots
    assert result.cycles_per_iter == cycles and result.t_loop == cycles
    assert result.binding_bottleneck == "dispatch" and result.facile_bottleneck == "Issue"
    assert [u.unlaminated for u in units_of(loop)].count(True) == (2 if cycles == 1.75 else 0)


def test_tracer_unlamination_with_port_5_contention():
    """The tracer sits above the 1.25 bound for pointer increments, by design.

    uiCA's queue-length port binding sends about half of `add rsi` to p5, which `vpermd` also
    needs (dependent FMAs keep p0 and p1 queues long), giving ~1.525 cycles. Indexed addressing
    still costs more: unlamination makes issue width bind at 1.75.
    """
    pointer, indexed = simulate(hand(POINTER)), simulate(hand(INDEXED))
    assert pointer.cycles_per_iter == pytest.approx(1.525, abs=0.01)
    assert indexed.cycles_per_iter == pytest.approx(1.75, abs=0.01)
    assert max(pointer.port_busy, key=pointer.port_busy.get) == "p5"
    assert pointer.port_busy["p5"] / pointer.iterations > 1.4  # vpermd alone would be 1.0
    assert pointer.stalls["PORT_CONTENTION"] > 0


# ---- FP64 dot product -------------------------------------------------------

DOT = """
double dot(const double* __restrict a, const double* __restrict b, long n) {
    double sum = 0.0;
    #pragma clang loop interleave_count(%d)
    for (long i = 0; i < n; ++i) sum += a[i] * b[i];
    return sum;
}
"""


def test_single_accumulator_dot_is_latency_bound():
    result = analyze(compiled(DOT % 1))
    assert result.bounds["precedence"] == 4.0 and result.cycles_per_iter == 4.0
    assert result.binding_bottleneck == "dependency_chain"
    assert any("vfmadd231pd ymm" in text for text in result.critical_chain)


def test_unrolled_dot_is_load_port_bound():
    loop = compiled(DOT % 8)
    result = analyze(loop)
    assert sum(i.is_load for i in loop.instructions) == 16
    assert result.bounds["load_ports"] == 8.0 and result.cycles_per_iter == 8.0
    assert result.binding_bottleneck == "load_ports"
    assert result.bounds["precedence"] == 4.0 and result.bounds["dispatch"] == 6.5
    assert result.port_utilization["p2"] == result.port_utilization["p3"] == 100.0


# ---- fusion and idioms ------------------------------------------------------

def test_compare_and_branch_fuse_into_one_uop():
    [unit] = units_of(hand("cmp rax, rdx\njb .LBB0_1"))
    assert unit.slots == 1 and len(unit.instructions) == 2
    assert [(u.kind, u.ports) for u in unit.uops] == [("compute", (0, 6))]
    assert len(units_of(hand("inc rax\njb .LBB0_1"))) == 2  # inc leaves CF alone


@pytest.mark.parametrize("line", ["xor eax, eax", "vpxor xmm0, xmm0, xmm0", "vxorps ymm1, ymm1, ymm1",
                                  "vxorpd xmm2, xmm2, xmm2", "sub rcx, rcx"])
def test_zero_idioms_take_no_port_and_read_nothing(line):
    unit = units_of(hand(f"{line}\njmp .LBB0_1"))[0]
    assert unit.eliminated == "zero_idiom" and not unit.uops and not unit.data_reads and unit.slots == 1


def test_zero_idiom_breaks_a_loop_carried_chain():
    tail = "vaddpd ymm0, ymm0, ymm1\nadd rax, 1\ncmp rax, rdx\njb .LBB0_1"
    carried, broken = hand(tail), hand("vpxor xmm0, xmm0, xmm0\n" + tail)
    assert analyze(carried).bounds["precedence"] == 4.0
    assert analyze(broken).bounds["precedence"] == 1.0  # only the counter
    assert simulate(carried).cycles_per_iter == pytest.approx(4.0, abs=0.05)
    assert simulate(broken).cycles_per_iter < 1.5


def test_register_moves_are_eliminated_but_pass_the_value_on():
    loop = hand("vmovapd ymm2, ymm0\nvaddpd ymm0, ymm2, ymm1\nadd rax, 1\ncmp rax, rdx\njb .LBB0_1")
    move = units_of(loop)[0]
    assert move.eliminated == "move_elim" and not move.uops
    assert analyze(loop).bounds["precedence"] == 4.0
    assert simulate(loop).cycles_per_iter == pytest.approx(4.0, abs=0.05)


# ---- exact bounds -----------------------------------------------------------

def test_port_subset_bound_is_exact():
    from simulators.engine.analytical import port_subset_bound
    uops = [uops_db.MicroOp("compute", ports) for ports in [(0,), (0,), (0, 1), (1,), (1,), (0, 1, 5, 6)]]
    assert port_subset_bound(uops) == (2.5, frozenset({0, 1}))


def test_max_cycle_ratio_is_a_fraction():
    # 0 <-> 1 carries 7 cycles over 2 iterations; node 2 has a 3-cycle self loop.
    edges = [(0, 1, 3, 1), (1, 0, 4, 1), (0, 2, 1, 0), (2, 2, 3, 1)]
    ratio, cycle = facile_engine.max_cycle_ratio(3, edges)
    assert ratio == Fraction(7, 2) and sorted(cycle) == [0, 1]
    assert facile_engine.max_cycle_ratio(3, [(0, 1, 4, 0), (1, 2, 4, 0)]) == (0, [])


def brute_force_ratio(count, edges):
    best = Fraction(0)
    for size in range(1, count + 1):
        for nodes in permutations(range(count), size):
            if nodes[0] != min(nodes):
                continue
            steps = [[(c, d) for p, q, c, d in edges if (p, q) == (a, b)]
                     for a, b in zip(nodes, nodes[1:] + nodes[:1])]
            if not all(steps):
                continue
            paths = [(0, 0)]
            for options in steps:
                paths = [(c + oc, d + od) for c, d in paths for oc, od in options]
            best = max([best] + [Fraction(c, d) for c, d in paths if d])
    return best


def test_max_cycle_ratio_matches_brute_force():
    rng = random.Random(7)
    for _ in range(300):
        count = rng.randint(1, 5)
        # Same-iteration edges only point forward, as in real code.
        edges = []
        for _ in range(rng.randint(1, 9)):
            a, b = rng.randrange(count), rng.randrange(count)
            edges.append((a, b, rng.randint(0, 9), 0 if a < b and rng.random() < 0.6 else rng.randint(1, 2)))
        assert facile_engine.max_cycle_ratio(count, edges)[0] == brute_force_ratio(count, edges), edges


# ---- front end --------------------------------------------------------------

def encoded(length, prefixes=0, lcp=False):
    return SimpleNamespace(length=length, lcp=lcp, encoding=bytes([0x66] * prefixes + [0x90] * (length - prefixes)))


@pytest.mark.parametrize("text, expected", [
    ("90", 0), ("4883c001", 1), ("66053412", 1), ("c5fd100cce", 2), ("c4e2f5b804c7", 3), ("62f1fd48100e", 4),
])
def test_opcode_offset_skips_prefixes(text, expected):
    assert facile_engine.opcode_offset(bytes.fromhex(text)) == expected


def test_boundary_crossing_costs_one_predecode_slot():
    first = [encoded(3), encoded(3), encoded(3), encoded(3), encoded(2)]  # five slots, bytes 0-13
    # The sixth starts at byte 14 and ends at 17: its opcode adds a sixth slot to block 0.
    assert facile_engine.predecode_bound(first + [encoded(4), encoded(14)]) == 3
    # With the opcode itself in block 1 there is no extra slot.
    assert facile_engine.predecode_bound(first + [encoded(4, prefixes=2), encoded(14)]) == 2
    # An extra slot that still fits the cycle is free.
    assert facile_engine.predecode_bound([encoded(14), encoded(4), encoded(14)]) == 2


def test_lcp_costs_three_cycles():
    prefixed = hand("add ax, 4660\njmp .LBB0_1").instructions
    with_lcp = facile_engine.predecode_bound(prefixed)
    prefixed[0].lcp = False
    assert with_lcp == facile_engine.predecode_bound(prefixed) + 3


def test_block_too_dense_for_the_dsb_uses_the_decoders():
    loop = hand("nop\n" * 28 + "jmp .LBB0_1")
    result = analyze(loop)
    assert result.mode == "unrolled" and any("DSB" in note for note in result.unmodeled)
    assert result.cycles_per_iter == result.t_unrolled > 29 / 4 - 0.01
    assert simulate(loop).cycles_per_iter == pytest.approx(result.cycles_per_iter, rel=0.1)


def test_straight_line_reports_unrolled_throughput():
    asm = ".intel_syntax noprefix\nf:\nimul rax, rbx\nimul rax, rcx\nret\n"
    block = asm_parser.straight_line(asm_parser.parse(asm, skylake()), skylake())
    result = analyze(block)
    assert result.mode == "unrolled" and result.t_loop is None
    assert result.cycles_per_iter == 6.0 and result.binding_bottleneck == "dependency_chain"


def test_awkward_instructions_do_not_hang():
    loop = hand("div rcx\npush rax\npop rbx\nvzeroupper\nadd rsi, 1\ncmp rsi, rdi\njb .LBB0_1")
    assert analyze(loop).bounds["divider"] > 0
    assert simulate(loop, iterations=40).cycles_per_iter > 5


# ---- Facile against the tracer ----------------------------------------------

KERNELS = {
    "dot_one_accumulator": DOT % 1,
    "dot_unrolled": DOT % 8,
    "saxpy": """void f(float* __restrict y, const float* __restrict x, float a, long n) {
                    for (long i = 0; i < n; ++i) y[i] += a * x[i]; }""",
    "int_sum": "long f(const long* a, long n) { long s = 0; for (long i = 0; i < n; ++i) s += a[i]; return s; }",
    "triad": """void f(double* __restrict a, const double* __restrict b, const double* __restrict c, double s, long n) {
                    for (long i = 0; i < n; ++i) a[i] = b[i] + s * c[i]; }""",
    "scalar_fma_chain": """double f(const double* a, double x, long n) { double s = 0;
                    #pragma clang loop vectorize(disable) unroll(disable)
                    for (long i = 0; i < n; ++i) s = s * x + a[i];
                    return s; }""",
}


@pytest.mark.parametrize("name", KERNELS)
def test_facile_and_tracer_agree(name):
    loop = compiled(KERNELS[name])
    bound, traced = analyze(loop), simulate(loop, events=False)
    assert not [i.text for i in loop.instructions if i.fallback]
    assert traced.cycles_per_iter == pytest.approx(bound.cycles_per_iter, rel=0.10)
    assert traced.report[0]["bottleneck"] == bound.binding_bottleneck
    assert traced.events == []


def test_trace_follows_the_archloop_schema():
    result = simulate(compiled(KERNELS["saxpy"]), iterations=20)
    trace = result.trace()
    Draft202012Validator(json.loads(TRACE_SCHEMA.read_text())).validate(trace)
    cycles = [e["c"] for e in trace["events"]]
    assert cycles == sorted(cycles)
    assert {"fetch", "rename", "dispatch", "issue", "stage_enter", "insn_execute", "stall"} <= \
        {e["kind"] for e in trace["events"]}
    assert sum(result.port_busy.values()) == sum(e["kind"] == "issue" for e in trace["events"])
    assert result.max_inflight <= skylake()["ooo"]["rob_entries"]
