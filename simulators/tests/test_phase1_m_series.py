import json
import logging
import platform
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from simulators.frontend import aarch64_parser as parser
from simulators.frontend import compiler_driver as driver
from simulators.profiles import loader

SIM_DIR = Path(__file__).resolve().parents[1]
PROFILE_IDS = ["apple_m1_firestorm", "apple_m3_everest", "apple_m4_everest", "llvm_cyclone_baseline"]
X86_IDS = ["amd_zen4", "amd_zen5", "intel_raptor_cove", "intel_skylake"]

DOT = """
#include <cstddef>
float dot(const float* a, const float* b, size_t n) {
    float sum = 0.0f;
    for (size_t i = 0; i < n; ++i) sum += a[i] * b[i];
    return sum;
}
"""


# ---- profiles ---------------------------------------------------------------

def test_registry_lists_every_profile():
    assert loader.list_profiles() == sorted(PROFILE_IDS + X86_IDS + ["oryon_x1e_80_100"])
    assert loader.get_profile("apple-m4")["id"] == "apple_m4_everest"
    with pytest.raises(KeyError, match="apple_m1_firestorm"):
        loader.get_profile("apple-m9")


@pytest.mark.parametrize("pid", PROFILE_IDS)
def test_profile_validates(pid):
    loader.validate_profile(json.loads((SIM_DIR / "profiles" / f"{pid}.json").read_text()))


@pytest.mark.parametrize("pid", X86_IDS)
def test_x86_profiles_are_registered(pid):
    profile = loader.get_profile(pid)
    assert profile["isa"]["arch"] == "x86_64" and "x86_ext" in profile
    assert loader.get_profile(profile["isa"]["mcpu"])["id"] == pid


def test_invalid_profiles_are_rejected():
    missing = loader.get_profile("apple-m1")
    del missing["memory"]
    with pytest.raises(loader.ProfileError, match="memory"):
        loader.validate_profile(missing)
    dangling = loader.get_profile("apple-m1")
    dangling["instruction_classes"]["fp_fma"]["ports"] = ["u99"]
    with pytest.raises(loader.ProfileError, match="u99"):
        loader.validate_profile(dangling)


@pytest.mark.parametrize("name,width,alus,fma,dram,ghz", [
    ("apple-m1", 8, 6, 4, 68, 3.228),
    ("apple-m3", 9, 8, 4, 100, 4.056),
    ("apple-m4", 10, 8, 3, 120, 4.512),
])
def test_profile_key_parameters(name, width, alus, fma, dram, ghz):
    p = loader.get_profile(name)
    assert p["frontend"]["decode_width"] == p["frontend"]["dispatch_width"] == width
    assert sum(port["kind"] == "int" for port in p["ports"]) == alus
    assert p["instruction_classes"]["fp_fma"]["latency"] == fma
    assert p["instruction_classes"]["fp_mul"]["latency"] == fma
    assert (p["memory"]["dram_bandwidth_gbs"], p["clock"]["peak_ghz"]) == (dram, ghz)


# ---- trace schema -----------------------------------------------------------

def _trace_validator():
    schema = json.loads((SIM_DIR / "schemas" / "sim_trace.schema.json").read_text())
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def _sample_trace():
    base = {"c": 0, "core": 0, "seq": 0, "pc": "0x0", "insn": "fmla.4s v0, v1, v2", "flags": 0}
    return {
        "header": {"schema": "archloop-sim-trace", "version": 1, "profile": "apple_m4_everest", "cores": 1,
                   "ports": [{"index": 0, "id": "u1"}]},
        "events": [
            {**base, "comp": "issue", "kind": "issue", "pipe": 0, "slot": 0},
            {**base, "comp": "pipe", "kind": "stage_enter", "pipe": 0, "stage": 1, "latency": 3},
            {**base, "c": 1, "comp": "issue", "kind": "stall", "reason": "raw_hazard", "pipe": 0, "detail": 0},
            {**base, "c": 3, "comp": "pipe", "kind": "insn_execute"},
        ],
        "report": [{"core": 0, "cycles": 4, "retired": 1, "ipc": 0.25, "cpi": 4.0, "dispatch_rate": 0.25,
                    "breakdown": [{"name": "RAW hazard", "count": 1}], "single": [], "bottleneck": "RAW hazard"}],
        "verification_card": {"functional_status": "not_run", "predicted_speedup_range": None,
                              "directional_confidence": "WithinNoise", "bottleneck_before": None,
                              "bottleneck_after": None, "calibration_note": "hand-built sample"},
    }


def test_sample_trace_validates():
    _trace_validator().validate(_sample_trace())


@pytest.mark.parametrize("patch", [{"kind": "issue"}, {"kind": "stall", "reason": "bogus", "pipe": 0, "detail": 0},
                                   {"surprise": 1}])
def test_bad_trace_events_are_rejected(patch):
    trace = _sample_trace()
    trace["events"] = [{**trace["events"][3], **patch}]
    assert not _trace_validator().is_valid(trace)


# ---- compiler driver --------------------------------------------------------

@pytest.mark.parametrize("flag", ["-march=armv9-a", "-march=armv8-a+sve", "-mcpu=apple-m1"])
def test_driver_rejects_forbidden_flags(flag):
    with pytest.raises(driver.ForbiddenFlagError):
        driver.compile_kernel(DOT, loader.get_profile("apple-m4"), extra_flags=[flag])


def test_cyclone_model_warning_is_logged(caplog):
    with caplog.at_level(logging.WARNING):
        assert driver.check_llvm_mca_model("apple-m4")
    assert "CycloneModel" in caplog.text
    assert driver.check_llvm_mca_model("neoverse-v2") is None


# ---- real Clang output ------------------------------------------------------

needs_clang = pytest.mark.skipif(not driver.find_clang(), reason="clang++ not available")


def lacks_apple_sdk():
    """True where Apple targets cannot include C++ headers. Never true on macOS: a failure there is a bug."""
    if platform.system() == "Darwin":
        return False
    try:
        driver.compile_kernel("#include <cstddef>\nint f() { return 1; }", loader.get_profile("apple-m4"))
    except driver.CompileError:
        return True
    return False


needs_apple_sdk = pytest.mark.skipif(
    lacks_apple_sdk(), reason="needs the macOS SDK: Clang finds no C++ headers for arm64-apple-macosx on this host")


@needs_clang
@needs_apple_sdk
@pytest.mark.parametrize("mcpu", ["apple-m1", "apple-m4"])
def test_dot_product_hot_loop(mcpu):
    profile = loader.get_profile(mcpu)
    result = driver.compile_kernel(DOT, profile)
    assert f"-mcpu={mcpu}" in result.cmd and not any(f.startswith("-march") for f in result.cmd)
    assert any("CycloneModel" in w for w in result.warnings)

    blocks = parser.parse_asm(result.asm, profile)
    loop = parser.hot_loop(blocks)
    assert loop is not None and len(loop.blocks) == 1
    assert loop.symbol.startswith("_Z3dot")  # Darwin leading underscore removed
    body = loop.instructions
    assert body[-1].mnemonic == "b.ne" and body[-1].operands == [loop.label]
    assert not any(i.mnemonic.startswith(".") or i.raw_line.rstrip().endswith(":") for i in body)
    assert not any(i.instruction_class == "unknown" for i in body)

    # q-register loads: Clang uses ldp in the unrolled loop, ldr in the remainder loop.
    loads = [i for i in body if i.is_load]
    assert loads
    for i in loads:
        assert i.mnemonic in ("ldr", "ldur", "ldp") and i.operands[0].startswith("q")
        assert i.instruction_class == ("load_pair" if i.mnemonic == "ldp" else "load")
        vectors = [r for r in i.dst_regs if r.startswith("v")]
        assert len(vectors) == (2 if i.mnemonic == "ldp" else 1)
        bases = [r for r in i.src_regs if r.startswith("x")]
        assert bases
        if "], #" in i.raw_line:  # post-index writes the base back
            assert bases[0] in i.dst_regs

    fmas = [i for i in body if i.mnemonic == "fmla"]
    assert fmas
    loaded = {r for i in loads for r in i.dst_regs if r.startswith("v")}
    for i in fmas:
        assert i.arrangement == "4s" and i.instruction_class == "fp_fma"
        assert i.dst_regs[0] in i.src_regs  # accumulator RAW chain
        assert set(i.src_regs) - set(i.dst_regs) <= loaded

    all_ldr_q = [i for b in blocks for i in b.instructions if i.mnemonic == "ldr" and i.operands[0].startswith("q")]
    assert all_ldr_q and all(i.instruction_class == "load" and i.dst_regs[0].startswith("v") for i in all_ldr_q)

    subs, branch = body[-2], body[-1]
    assert subs.mnemonic == "subs" and subs.is_flag_setter and "nzcv" in subs.dst_regs
    assert "nzcv" in branch.src_regs
    assert subs.fusion_group is not None and subs.fusion_group == branch.fusion_group
    assert parser.count_dispatch_uops([subs, branch]) == 1
    assert parser.count_dispatch_uops(body) == len(body) - 1


# ---- tagging and decoding ---------------------------------------------------

@pytest.mark.parametrize("line,kind", [
    ("mov x0, #0", "zero_idiom"),
    ("mov x8, #0                          ; =0x0", "zero_idiom"),
    ("mov x1, x2", "move_elim"),
    ("mov.16b v0, v1", "move_elim"),
    ("mov v0.16b, v1.16b", "move_elim"),
    ("nop", "nop"),
    ("b LBB0_13", "branch"),
    ("eor x0, x0, x0", None),
    ("sub x0, x0, x0", None),
    ("mov w1, w2", None),
    ("mov w0, #0", None),
    ("mov x0, #1", None),
    ("mov x29, sp", None),
    ("mov.8b v0, v1", None),
    ("b.ne LBB0_7", None),
])
def test_zero_cycle_tagging(line, kind):
    assert parser.decode_instruction(line).zero_cycle == kind


@pytest.mark.parametrize("asm,fused", [
    ("cmp x0, x1\nb.eq L1", True),
    ("tst x0, #3\nb.ne L1", True),
    ("adds x0, x0, #1\nb.lo L1", True),
    ("sub x0, x0, #1\ncbnz x0, L1", True),
    ("sub x0, x0, #1\ncbnz x5, L1", False),
    ("aese.16b v0, v1\naesmc.16b v0, v0", True),
    ("aese.16b v0, v1\naesmc.16b v2, v2", False),
    ("add x0, x0, #1\nb.ne L1", False),
])
def test_macro_fusion(asm, fused):
    instructions = parser.parse_asm(asm)[0].instructions
    assert parser.count_dispatch_uops(instructions) == (1 if fused else 2)


@pytest.mark.parametrize("line,dst,src,cls", [
    ("ldr q0, [x1], #16", {"v0", "x1"}, {"x1"}, "load"),
    ("ldr q0, [x1, #-32]!", {"v0", "x1"}, {"x1"}, "load"),
    ("ldr s1, [x0, x8, lsl #2]", {"v1"}, {"x0", "x8"}, "load"),
    ("str q0, [x2, #16]", set(), {"v0", "x2"}, "store"),
    ("stp x29, x30, [sp, #-16]!", {"sp"}, {"x29", "x30", "sp"}, "store_pair"),
    ("ld1.4s { v0, v1 }, [x0], #32", {"v0", "v1", "x0"}, {"x0"}, "load"),
    ("fmla.4s v0, v1, v2[1]", {"v0"}, {"v0", "v1", "v2"}, "fp_fma"),
    ("fmadd s0, s1, s2, s3", {"v0"}, {"v1", "v2", "v3"}, "fp_fma"),
    ("madd x0, x1, x2, x3", {"x0"}, {"x1", "x2", "x3"}, "int_madd"),
    ("add x0, x1, x2, lsl #3", {"x0"}, {"x1", "x2"}, "int_alu_shifted"),
    ("add x0, x1, #1, lsl #12", {"x0"}, {"x1"}, "int_alu"),
    ("subs xzr, x1, x2", {"nzcv"}, {"x1", "x2"}, "int_alu"),
    ("csel x0, x1, x2, lt", {"x0"}, {"x1", "x2", "nzcv"}, "int_csel"),
    ("fmov x0, d1", {"x0"}, {"v1"}, "gpr_simd_xfer"),
    ("dup.4s v0, w1", {"v0"}, {"x1"}, "gpr_simd_xfer"),
    ("fdiv.2d v0, v1, v2", {"v0"}, {"v1", "v2"}, "fp_div_d"),
    ("fsqrt s0, s1", {"v0"}, {"v1"}, "fp_sqrt_s"),
    ("faddp.2s s0, v0", {"v0"}, {"v0"}, "fp_add"),
    ("bl _memcpy", {"x30"}, set(), "branch"),
    ("ret", set(), {"x30"}, "branch_indirect"),
])
def test_decode(line, dst, src, cls):
    i = parser.decode_instruction(line)
    assert (set(i.dst_regs), set(i.src_regs), i.instruction_class) == (dst, src, cls)


@pytest.mark.parametrize("pid", PROFILE_IDS)
def test_every_parser_class_has_a_timing(pid):
    classes = loader.get_profile(pid)["instruction_classes"]
    lines = ["add x0, x1, x2", "csel x0, x1, x2, eq", "mul x0, x1, x2", "sdiv x0, x1, x2", "ldp q0, q1, [x0]",
             "str q0, [x0]", "add.4s v0, v1, v2", "sdot.4s v0, v1, v2", "fcvtzs.4s v0, v1", "aese.16b v0, v1",
             "movi.2d v0, #0", "fcmp s0, s1", "br x16", "crc32x w0, w1, x2", "nop"]
    assert {parser.decode_instruction(line).instruction_class for line in lines} <= set(classes)


def test_nested_loops_rank_inner_first():
    asm = """
_f:
LBB0_1:                                 ; =>This Loop Header: Depth=1
                                        ;     Child Loop BB0_2 Depth 2
    mov x9, #0
LBB0_2:                                 ;   Parent Loop BB0_1 Depth=1
                                        ; =>  This Inner Loop Header: Depth=2
    .loc 1 3 5
Lloh0:
    add x9, x9, #1
    cmp x9, x1
    b.ne LBB0_2
; %bb.3:
    subs x8, x8, #1
    b.ne LBB0_1
    ret
"""
    loops = parser.find_hot_loops(parser.parse_asm(asm))
    assert [(l.label, l.depth, l.symbol) for l in loops] == [("LBB0_2", 2, "f"), ("LBB0_1", 1, "f")]
    assert [i.mnemonic for i in loops[0].instructions] == ["add", "cmp", "b.ne"]
