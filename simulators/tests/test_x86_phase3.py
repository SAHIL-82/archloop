"""x86-64 phase 3: Raptor Cove, Zen 4 and Zen 5 in the analytical engine and the tracer.

Every number here is model output checked against uops.info or against the other engine.
Nothing is validated on hardware.
"""
import json
from functools import lru_cache
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from simulators.engine import analytical
from simulators.x86 import asm_parser, facile_engine, profile_loader, uica_tracer, uops_db, x86_compiler

pytestmark = pytest.mark.skipif(
    not (x86_compiler.find_clang() and x86_compiler.find_llvm_tool("llvm-mc")
         and x86_compiler.find_llvm_tool("llvm-objdump")),
    reason="needs clang++, llvm-mc and llvm-objdump")

TRACE_SCHEMA = Path(__file__).resolve().parents[1] / "schemas" / "sim_trace.schema.json"
SKL, RPC, ZEN4, ZEN5 = "intel_skylake", "intel_raptor_cove", "amd_zen4", "amd_zen5"
TARGETS = (SKL, RPC, ZEN4, ZEN5)


@lru_cache(maxsize=None)
def profile(target):
    return profile_loader.get_profile(target)


def hand(body, target):
    asm = f".intel_syntax noprefix\nkernel:\n.LBB0_1:\n{body}\n"
    return asm_parser.hot_loop(asm_parser.parse(asm, profile(target)), profile(target))


@lru_cache(maxsize=None)
def compiled(source, target):
    result = x86_compiler.compile_kernel(source, profile(target), syntax="intel")
    return asm_parser.hot_loop(asm_parser.parse(result.asm, profile(target)), profile(target))


def analyze(loop, target):
    return facile_engine.analyze(loop, profile(target))


def simulate(loop, target, **kwargs):
    return uica_tracer.simulate(loop, profile(target), **kwargs)


def units_of(loop, target):
    return uops_db.build_units(loop.instructions, profile(target))


def port_ids(uop, target):
    return {profile(target)["ports"][p]["id"] for p in uop.ports}


def validate(result):
    Draft202012Validator(json.loads(TRACE_SCHEMA.read_text())).validate(result.trace())


@pytest.mark.parametrize("target", TARGETS)
def test_profiles_still_validate(target):
    profile_loader.validate_profile(profile(target))


# ---- FP64 dot product scaling (case study A) --------------------------------

DOT = """
double dot(const double* __restrict a, const double* __restrict b, long n) {
    double sum = 0.0;
    #pragma clang loop interleave_count(%d)
    for (long i = 0; i < n; ++i) sum += a[i] * b[i];
    return sum;
}
"""


def doubles_per_iteration(loop):
    return sum(i.operands[0].width // 64 for i in loop.instructions if i.mnemonic.startswith("vfmadd"))


def cycles_per_double(target, accumulators):
    loop = compiled(DOT % accumulators, target)
    return analyze(loop, target).cycles_per_iter / doubles_per_iteration(loop)


@pytest.mark.parametrize("target, latency", [(SKL, 4), (RPC, 4), (ZEN4, 4), (ZEN5, 3)])
def test_single_accumulator_dot_is_bound_by_fma_latency(target, latency):
    loop = compiled(DOT % 1, target)
    result = analyze(loop, target)
    assert result.bounds["precedence"] == latency == result.cycles_per_iter
    assert result.binding_bottleneck == "dependency_chain"
    assert any(text.startswith("vfmadd") for text in result.critical_chain)
    assert simulate(loop, target, events=False).cycles_per_iter == latency


@pytest.mark.parametrize("target, width, cycles", [(SKL, 256, 8.0), (RPC, 256, 16 / 3),
                                                   (ZEN4, 512, 16.0), (ZEN5, 512, 8.0)])
def test_unrolled_dot_is_bound_by_load_throughput(target, width, cycles):
    loop = compiled(DOT % 8, target)
    result = analyze(loop, target)
    assert doubles_per_iteration(loop) == 8 * width // 64
    assert result.cycles_per_iter == pytest.approx(cycles, abs=0.001)
    assert result.binding_bottleneck == "load_ports"
    assert simulate(loop, target, events=False).cycles_per_iter == pytest.approx(cycles, rel=0.01)


def test_wider_load_paths_win():
    assert cycles_per_double(RPC, 8) < cycles_per_double(SKL, 8)  # 3 x 256b loads against 2
    assert cycles_per_double(ZEN5, 8) < cycles_per_double(ZEN4, 8)  # 2 x 512b against 1
    assert cycles_per_double(SKL, 8) / cycles_per_double(RPC, 8) == pytest.approx(1.5, rel=1e-4)
    assert cycles_per_double(ZEN4, 8) / cycles_per_double(ZEN5, 8) == pytest.approx(2.0, rel=1e-4)


# ---- Raptor Cove ------------------------------------------------------------

@pytest.mark.parametrize("line", ["vfmadd231pd zmm0, zmm1, zmm2", "vpaddd ymm16, ymm1, ymm2",
                                  "vaddpd ymm0 {k1}, ymm1, ymm2", "kmovw k1, eax"])
def test_raptor_cove_refuses_avx512(line):
    loop = hand(f"{line}\nadd rax, 1\ncmp rax, rdx\njne .LBB0_1", RPC)
    with pytest.raises(uops_db.FusedOffISA, match="fused off"):
        analyze(loop, RPC)
    with pytest.raises(uops_db.FusedOffISA):
        simulate(loop, RPC)


def test_raptor_cove_compiles_without_zmm():
    loop = compiled(DOT % 8, RPC)
    assert not [i.text for i in loop.instructions if "zmm" in i.text]


def test_raptor_cove_fp_add_takes_two_cycles():
    body = "vaddps ymm0, ymm0, ymm1\nadd rax, 1\ncmp rax, rdx\njne .LBB0_1"
    assert analyze(hand(body, RPC), RPC).bounds["precedence"] == 2.0
    assert analyze(hand(body, SKL), SKL).bounds["precedence"] == 4.0
    assert port_ids(units_of(hand(body, RPC), RPC)[0].uops[0], RPC) == {"p1", "p5"}


def test_raptor_cove_renames_away_lea_and_immediate_adds():
    body = "lea rax, [rbx]\nadd rcx, 8\nxor edx, edx\nmov rsi, rdi\ndec r8\njne .LBB0_1"
    units = units_of(hand(body, RPC), RPC)
    assert [u.eliminated for u in units[:4]] == ["lea_elim", "imm_elim", "zero_idiom", "move_elim"]
    assert all(not u.uops and u.slots == 1 for u in units[:4])
    assert all(u.uops for u in units_of(hand(body, SKL), SKL)[:2])  # Skylake executes both
    result = simulate(hand(body, RPC), RPC, iterations=30)
    validate(result)
    assert {e.get("cause") for e in result.events if e["kind"] == "rename"} >= {"lea_elim", "imm_elim"}


def test_a_fused_immediate_add_still_executes():
    units = units_of(hand("add rax, 1\njne .LBB0_1", RPC), RPC)
    assert len(units) == 1 and units[0].eliminated is None
    assert [u.kind for u in units[0].uops] == ["compute"]
    assert analyze(hand("add rax, 1\njne .LBB0_1", RPC), RPC).bounds["precedence"] == 1.0


def test_raptor_cove_idiv_is_three_uops_without_microcode():
    unit = units_of(hand("idiv rcx\nadd rsi, 1\ncmp rsi, rdi\njne .LBB0_1", RPC), RPC)[0]
    assert unit.uops_ms == 0 and unit.div_cycles == 10
    assert [port_ids(u, RPC) for u in unit.uops] == [{"p1"}] * 3


def test_raptor_cove_has_three_load_two_store_ports():
    pipes = uops_db.Pipes(profile(RPC))
    assert [len(pipes.load), len(pipes.store_addr), len(pipes.store_data)] == [3, 2, 2]


# ---- Zen --------------------------------------------------------------------

POINTER = """vfmadd231pd ymm0, ymm1, ymmword ptr [rsi]
vfmadd231pd ymm2, ymm1, ymmword ptr [rsi + 32]
add rsi, 64
cmp rsi, rdx
jb .LBB0_1"""
INDEXED = """vfmadd231pd ymm0, ymm1, ymmword ptr [rsi + rax*8]
vfmadd231pd ymm2, ymm1, ymmword ptr [rsi + rax*8 + 32]
add rax, 8
cmp rax, rdx
jb .LBB0_1"""


@pytest.mark.parametrize("target, pointer, indexed", [(ZEN4, 4, 6), (ZEN5, 4, 4)])
def test_zen4_indexed_addressing_is_a_fastpath_double(target, pointer, indexed):
    plain, two = analyze(hand(POINTER, target), target), analyze(hand(INDEXED, target), target)
    assert (plain.dispatch_uops, two.dispatch_uops) == (pointer, indexed)
    assert two.bounds["dispatch"] >= plain.bounds["dispatch"]
    assert two.bounds["op_cache"] >= plain.bounds["op_cache"]
    assert any("2 macro-ops" in note for note in two.unmodeled) == (target == ZEN4)


def test_zen4_uses_the_table_count_when_it_has_one():
    unit = units_of(hand("add rax, qword ptr [rsi + rbx]\njne .LBB0_1", ZEN4), ZEN4)[0]
    assert unit.slots == 2 and not unit.assumed_double


FMA_THROUGHPUT = "\n".join(f"vfmadd231pd zmm{n}, zmm8, zmm9" for n in range(8)) + "\ndec rax\njne .LBB0_1"


@pytest.mark.parametrize("target, pumps, per_fma", [(ZEN4, 2, 1.0), (ZEN5, 1, 0.5)])
def test_zen4_double_pumps_512_bit_and_zen5_does_not(target, pumps, per_fma):
    loop = hand(FMA_THROUGHPUT, target)
    unit = units_of(loop, target)[0]
    assert unit.slots == 1 and [u.port_cycles for u in unit.uops] == [pumps]
    assert analyze(loop, target).cycles_per_iter / 8 == per_fma
    assert simulate(loop, target, events=False).cycles_per_iter / 8 == pytest.approx(per_fma, rel=0.05)


IMULS = "\n".join(f"imul {r}, rdi, 7" for r in
                  ("rax", "rbx", "rcx", "rdx", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15") * 3)
IMULS += "\nadd rsi, 1\ncmp rsi, rbp\njne .LBB0_1"


@pytest.mark.parametrize("target, per_imul", [(SKL, 1.0), (RPC, 1.0), (ZEN4, 1.0), (ZEN5, 1 / 3)])
def test_imul_throughput(target, per_imul):
    """36 independent IMULs. On Zen 5 the fused loop branch shares the 3 multiply pipes: 37 / 3."""
    loop = hand(IMULS, target)
    assert analyze(loop, target).cycles_per_iter / 36 == pytest.approx(per_imul, rel=0.03)
    assert simulate(loop, target, events=False).cycles_per_iter / 36 == pytest.approx(per_imul, rel=0.10)


@pytest.mark.parametrize("target", [ZEN4, ZEN5])
def test_zen_renames_away_base_lea_and_vector_moves(target):
    units = units_of(hand("lea rax, [rbx]\nvmovapd zmm1, zmm2\nvpxor xmm3, xmm3, xmm3\n"
                          "lea rcx, [rbx + 8]\ndec r8\njne .LBB0_1", target), target)
    assert [u.eliminated for u in units[:4]] == ["lea_elim", "move_elim", "zero_idiom", None]
    assert [len(u.uops) for u in units[:4]] == [0, 0, 0, 1]


AMD_CALIBRATION = [
    "add rax, qword ptr [rsi]", "mov rax, qword ptr [rsi]", "mov qword ptr [rsi], rax", "imul rax, rbx",
    "idiv rcx", "shl rax, 3", "lea rax, [rbx + 8]", "popcnt rax, rbx",
    "vmovupd ymm0, ymmword ptr [rsi]", "vmovupd zmm0, zmmword ptr [rsi]",
    "vmovupd ymmword ptr [rsi], ymm0", "vmovupd zmmword ptr [rsi], zmm0",
    "vfmadd231pd ymm0, ymm1, ymm2", "vfmadd231pd zmm0, zmm1, zmm2", "vfmadd231pd zmm0, zmm1, zmmword ptr [rsi]",
    "vaddps ymm0, ymm1, ymm2", "vaddpd zmm0, zmm1, zmm2", "vpshufb zmm0, zmm1, zmm2",
    "vpaddq ymm0, ymm1, ymm2", "vdivpd ymm0, ymm1, ymm2", "vpermd ymm0, ymm1, ymm2",
]


def port_throughput(line, target):
    instruction = asm_parser.parse_instruction(line)
    uops_db.annotate(instruction, profile(target))
    unit = uops_db.build_units([instruction], profile(target))[0]
    bound = max(analytical.port_subset_bound(unit.uops)[0], unit.div_cycles,
                unit.slots / profile(target)["frontend"]["dispatch_width"])
    return bound, instruction


@pytest.mark.parametrize("target", [ZEN4, ZEN5])
@pytest.mark.parametrize("line", AMD_CALIBRATION)
def test_synthesized_amd_pipes_match_measured_throughput(line, target):
    bound, instruction = port_throughput(line, target)
    assert not instruction.fallback
    measured = min(instruction.record[k] for k in ("tp_unrolled", "tp_loop") if instruction.record[k])
    assert bound == pytest.approx(measured, rel=0.15)


def test_zen5_register_add_is_a_known_miss():
    bound, instruction = port_throughput("add rax, rbx", ZEN5)
    assert bound == pytest.approx(1 / 6) and instruction.record["tp_loop"] == 0.2  # 6 ALUs, 5 measured


def test_zen5_says_its_latencies_are_measured():
    assert any("uops.info measurements" in n for n in analyze(compiled(DOT % 1, ZEN5), ZEN5).unmodeled)


# ---- Facile against the tracer, on every target -----------------------------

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


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("name", KERNELS)
def test_facile_and_tracer_agree(name, target):
    loop = compiled(KERNELS[name], target)
    bound, traced = analyze(loop, target), simulate(loop, target, events=False)
    assert not [i.text for i in loop.instructions if i.fallback]
    assert traced.cycles_per_iter == pytest.approx(bound.cycles_per_iter, rel=0.10)
    assert traced.report[0]["bottleneck"] == bound.binding_bottleneck


@pytest.mark.parametrize("target", TARGETS)
def test_traces_follow_the_archloop_schema(target):
    result = simulate(compiled(KERNELS["triad"], target), target, iterations=20)
    validate(result)
    assert result.profile == target
    cycles = [e["c"] for e in result.events]
    assert cycles == sorted(cycles)
    assert sum(result.port_busy.values()) == sum(e["kind"] == "issue" for e in result.events)
    assert result.max_inflight <= profile(target)["ooo"]["rob_entries"]
    used = {port for port, count in result.port_busy.items() if count}
    assert used <= {p["id"] for p in profile(target)["ports"]}


@pytest.mark.parametrize("target", TARGETS)
def test_register_file_and_scheduler_pressure_stall_the_front_end(target):
    """A long divide with independent work behind it fills a structure, and the trace still validates."""
    body = "vdivsd xmm0, xmm0, xmm1\n" + "add rax, rbx\n" * 40 + "dec rcx\njne .LBB0_1"
    result = simulate(hand(body, target), target, iterations=30)
    validate(result)
    assert set(result.stalls) & {"ROB_FULL", "RS_FULL", "PRF_INT_FULL"}
