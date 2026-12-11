"""Oryon phase 1: profile stub, registry, ingested LLVM schedule and cross-compilation."""
import hashlib
import json
import re
import subprocess

import pytest

from simulators.engine import compare
from simulators.frontend import aarch64_parser as parser
from simulators.frontend import compiler_driver as driver
from simulators.oryon import profile_loader
from simulators.oryon.scripts import extract_oryon_sched as extractor
from simulators.profiles import loader

PID = "oryon_x1e_80_100"
TD = profile_loader.ORYON_DIR / "data" / "llvm" / "AArch64SchedOryon.td"
SCHED = profile_loader.ORYON_DIR / "data" / "sched" / "oryon_1.json"

DOT = """
#include <cstddef>
float dot(const float* a, const float* b, size_t n) {
    float sum = 0.0f;
    for (size_t i = 0; i < n; ++i) sum += a[i] * b[i];
    return sum;
}
"""

# One LLVM opcode per class whose timing the profile takes from the schedule.
OPCODES = {
    "int_alu": "ADDXrr", "int_alu_shifted": "ADDXrs", "int_csel": "CSELXr", "int_mul": "MADDXrrr",
    "int_madd": "MADDXrrr", "int_div": "SDIVWr", "int_crc": "CRC32Xrr", "branch": "Bcc", "branch_indirect": "BR",
    "load": "LDRQui", "load_pair": "LDPQi", "store": "STRQui", "store_pair": "STPQi", "simd_int_add": "ADDv4i32",
    "simd_int_mul": "MULv4i32", "simd_logic": "ANDv16i8", "simd_dot": "SDOTv16i8", "fp_add": "FADDv4f32",
    "fp_mul": "FMULv4f32", "fp_fma": "FMLAv4f32", "fp_move": "FMOVDr", "fp_compare": "FCMPSrr",
    "fp_div_s": "FDIVSrr", "fp_div_d": "FDIVDrr", "fp_sqrt_s": "FSQRTSr", "fp_sqrt_d": "FSQRTDr",
    "gpr_simd_xfer": "FMOVXDr", "crypto_aes": "AESErr",
}


def sched():
    return json.loads(SCHED.read_text())


def supports_oryon():
    clang = driver.find_clang()
    if not clang:
        return False
    cmd = [clang, "--target=aarch64-linux-gnu", "-mcpu=oryon-1", "-x", "c", "-S", "-o", "-", "-"]
    proc = subprocess.run(cmd, input="int x;", capture_output=True, text=True)
    return proc.returncode == 0 and "unknown" not in proc.stderr


needs_oryon_clang = pytest.mark.skipif(not supports_oryon(), reason="clang++ has no oryon-1")


# ---- registry and profile ---------------------------------------------------

@pytest.mark.parametrize("name", [PID, "snapdragon-x-elite", "oryon-1"])
def test_registry_resolves_every_name(name):
    assert loader.get_profile(name)["id"] == PID
    assert profile_loader.get_profile(name)["id"] == PID


def test_stub_is_listed_only_on_request():
    assert PID not in loader.list_profiles()
    assert set(loader.list_profiles(include_stubs=True)) - set(loader.list_profiles()) == {PID}


def test_profile_metadata():
    p = loader.get_profile("snapdragon-x-elite")
    ext, memory = p["oryon_ext"], p["memory"]
    profile_loader.validate_profile(p)
    assert (p["family"], p["lifecycle"], p["calibration_status"]) == ("snapdragon", "stub", "estimated")
    assert ext["sku"] == "X1E-80-100"
    assert ext["topology"] == {"cores": 12, "clusters": 3, "cores_per_cluster": 4, "efficiency_cores": 0,
                               "smt": False}
    assert ext["clocks_ghz"] == {"boost_1_2_core": 4.0, "all_core": 3.4, "sustained_ultrabook": 2.7}
    assert p["clock"]["peak_ghz"] * p["clock"]["sustained_thermal_factor"] == pytest.approx(2.7)
    assert set(ext["features"]["disabled"]) == {"sve", "sve2", "sme", "sme2", "mte", "amx", "hardware_tso"}
    assert {"neon", "fp16", "dotprod", "i8mm", "bf16", "lse", "lrcpc2", "ecv", "afp", "rpres"} <= set(
        p["isa"]["extensions"])
    assert [p["frontend"]["decode_width"], ext["geometry"]["rename_width"], ext["geometry"]["retire_width"],
            p["ooo"]["rob_entries"]] == [8, 8, 8, 680]
    assert [(memory[k]["size_kib"], memory[k]["ways"]) for k in ("l1i", "l1d", "l2")] == [
        (192, 6), (96, 6), (12288, 12)]
    assert memory["l3_or_slc"]["size_kib"] == 6144 and memory["page_size_kb"] == 4
    assert (memory["dram_bandwidth_gbs"], ext["dram"]["sustained_gbs"]) == (135.17, 112)
    assert [port["kind"] for port in p["ports"]] == ["int"] * 6 + ["lsu"] * 6 + ["fp_simd"] * 4


@pytest.mark.parametrize("break_it", [
    lambda p: p.pop("oryon_ext"),
    lambda p: p["oryon_ext"].pop("sku"),
    lambda p: p["oryon_ext"]["topology"].update(cores=10),
    lambda p: p["isa"]["extensions"].append("sve"),
    lambda p: p["isa"].update(arch="x86_64"),
    lambda p: p.update(lifecycle="beta"),
])
def test_broken_profiles_are_rejected(break_it):
    profile = loader.get_profile(PID)
    break_it(profile)
    with pytest.raises(loader.ProfileError):
        profile_loader.validate_profile(profile)


@pytest.mark.parametrize("call", [
    lambda: compare.compare(DOT, DOT, "snapdragon-x-elite"),
    lambda: compare.predict(DOT, PID),
    lambda: compare.simulate_kernel(DOT, "oryon-1"),
], ids=["compare", "predict", "simulate_kernel"])
def test_shared_engine_refuses_the_stub(call):
    with pytest.raises(compare.UnmodeledProcessor, match="stub"):
        call()


# ---- ingested schedule ------------------------------------------------------

def test_vendored_source_matches_its_record():
    source = json.loads(TD.with_name("SOURCE.json").read_text())
    digest = hashlib.sha256(TD.read_bytes()).hexdigest()
    assert source["sha256"] == digest == sched()["source_sha256"]


def test_committed_table_is_what_the_extractor_writes(tmp_path):
    extractor.main(["--td", str(TD), "--out", str(tmp_path)])
    assert (tmp_path / "oryon_1.json").read_bytes() == SCHED.read_bytes()


def test_extractor_refuses_what_it_cannot_parse():
    with pytest.raises(ValueError, match="ProcResGroup"):
        extractor.parse(TD.read_text() + "\ndef X : ProcResGroup<[ORYONP0]> { let A = { 1 }; }\n")


def test_machine_model():
    table, llvm = sched(), loader.get_profile(PID)["oryon_ext"]["llvm"]
    model = table["model"]
    assert (model["IssueWidth"], model["MicroOpBufferSize"], model["LoadLatency"], model["MispredictPenalty"]) == (
        14, 376, 4, 13)
    assert (llvm["issue_width"], llvm["micro_op_buffer"]) == (14, 376)
    issue_ports = {int(m[1]) for name in table["resources"] if (m := re.match(r"ORYONP(\d+)", name))}
    assert issue_ports == set(range(16))
    for group, size in llvm["buffer_sizes"].items():
        assert table["groups"][group]["buffer_size"] == size
    assert table["resources"]["ORYONP4"]["super_declared"] == ["ORYONI4FP0", "ORYONFP0I4"]
    assert table["resources"]["ORYONP4"]["super"] == "ORYONFP0I4"


def test_class_timings_match_the_schedule():
    profile, table = loader.get_profile(PID), sched()
    classes = profile["instruction_classes"]
    assert set(OPCODES) == {k for k, c in classes.items() if c["source"] == "derived"}
    for name, opcode in OPCODES.items():
        write = extractor.resolve(table, opcode)
        assert (classes[name]["latency"], classes[name]["uops"]) == (write["latency"], write["num_micro_ops"]), name
        group = write["resources"][0]
        if group in ("ORYONST", "ORYONV2I"):  # modelled on the store-data and FP0/FP1 ports
            continue
        members = [int(re.match(r"ORYONP(\d+)", m)[1]) for m in table["groups"][group]["members"]]
        assert classes[name]["ports"] == [f"p{n}" for n in members], name


def test_every_parser_class_has_a_timing():
    classes = loader.get_profile(PID)["instruction_classes"]
    assert set(classes) == set(loader.get_profile("apple-m4")["instruction_classes"])


# ---- compile ----------------------------------------------------------------

SVE_SME = re.compile(r"\bz\d+\.[bhsdq]|\bp\d+/[zm]|\bptrue\b|\bwhile(lt|lo|le|ls)\b|\bsmstart\b|\bza\b|\brdvl\b")


@needs_oryon_clang
def test_dot_product_compiles_to_neon():
    profile = loader.get_profile("snapdragon-x-elite")
    result = driver.compile_kernel(DOT, profile)
    assert "-mcpu=oryon-1+fp16" in result.cmd and "aarch64-linux-gnu" in result.cmd
    assert result.mcpu == "oryon-1" and result.warnings == []
    assert not SVE_SME.search(result.asm)
    loop = parser.hot_loop(parser.parse_asm(result.asm, profile))
    assert loop is not None
    assert any(i.mnemonic == "fmla" and i.arrangement == "4s" for i in loop.instructions)
    assert not any(i.instruction_class == "unknown" for i in loop.instructions)


@needs_oryon_clang
def test_apple_command_is_unchanged():
    cmd = driver.compile_kernel("int f() { return 1; }", loader.get_profile("apple-m4")).cmd
    assert cmd[1:-1] == [*driver.BASE_FLAGS, "-mcpu=apple-m4", "-target", "arm64-apple-macosx", "-o", "-"]


@needs_oryon_clang
def test_fp16_vector_arithmetic_is_enabled():
    source = "void f(__fp16* __restrict a) { static_assert(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC, \"\"); }"
    driver.compile_kernel(source, loader.get_profile(PID))


@needs_oryon_clang
@pytest.mark.skipif(not driver.find_llvm_mca(), reason="llvm-mca not available")
def test_llvm_mca_uses_the_oryon_model():
    profile = loader.get_profile(PID)
    loop = parser.hot_loop(parser.parse_asm(driver.compile_kernel(DOT, profile).asm, profile))
    asm = "\n".join(i.raw_line for i in loop.instructions) + "\n"
    cmd = [driver.find_llvm_mca(), "-mtriple=aarch64-linux-gnu", "-mcpu=oryon-1", "-bottleneck-analysis"]
    proc = subprocess.run(cmd, input=asm, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    assert re.search(r"Dispatch Width:\s+14\b", proc.stdout)


@pytest.mark.parametrize("flag", ["-march=armv9-a", "-march=armv8-a+sve", "-march=armv8.6-a+sme",
                                  "-march=armv8.5-a+memtag", "-mcpu=apple-m4"])
def test_forbidden_flags(flag):
    with pytest.raises(driver.ForbiddenFlagError):
        driver.compile_kernel(DOT, loader.get_profile(PID), extra_flags=[flag])
