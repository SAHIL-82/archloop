"""x86-64 phase 1: profiles, uops.info tables and cross-compilation."""
import gzip
import json
import re
from functools import lru_cache

import pytest

from simulators.profiles import loader as arm_loader
from simulators.x86 import profile_loader, x86_compiler
from simulators.x86.scripts import extract_uops_tables as extractor

PROFILE_IDS = ["amd_zen4", "amd_zen5", "intel_raptor_cove", "intel_skylake"]
ZEN_IDS = ["amd_zen4", "amd_zen5"]

DOT = """
double dot(const double* __restrict a, const double* __restrict b, long n) {
    double sum = 0.0;
    for (long i = 0; i < n; ++i) sum += a[i] * b[i];
    return sum;
}
"""


@lru_cache(maxsize=None)
def table(arch):
    with gzip.open(profile_loader.X86_DIR / "data" / "uops" / f"{arch}.json.gz") as handle:
        return json.load(handle)


@lru_cache(maxsize=None)
def rows(arch):
    return {r["string"]: r for r in table(arch)["instructions"]}


def arch_of(pid):
    return profile_loader.get_profile(pid)["x86_ext"]["uops_table"]["arch"]


# ---- profiles ---------------------------------------------------------------

def test_registry_lists_the_four_targets():
    assert profile_loader.list_profiles() == PROFILE_IDS
    assert profile_loader.get_profile("znver5")["id"] == "amd_zen5"
    with pytest.raises(KeyError):
        profile_loader.get_profile("znver9")


def test_x86_profiles_are_in_the_public_registry():
    assert set(PROFILE_IDS) <= set(arm_loader.list_profiles())


@pytest.mark.parametrize("pid", PROFILE_IDS)
def test_profile_validates(pid):
    profile = json.loads((profile_loader.PROFILE_DIR / f"{pid}.json").read_text())
    profile_loader.validate_profile(profile)
    assert profile["id"] == pid
    assert (profile_loader.X86_DIR / profile["x86_ext"]["uops_table"]["path"]).is_file()


@pytest.mark.parametrize("break_it", [
    lambda p: p.pop("ooo"),
    lambda p: p.pop("x86_ext"),
    lambda p: p["x86_ext"].pop("uop_cache"),
    lambda p: p["x86_ext"].update(surprise=1),
    lambda p: p["instruction_classes"]["fp_fma"].update(ports=["p99"]),
    lambda p: p["isa"].update(arch="aarch64"),
])
def test_broken_profiles_are_rejected(break_it):
    profile = profile_loader.get_profile("intel_skylake")
    break_it(profile)
    with pytest.raises(arm_loader.ProfileError):
        profile_loader.validate_profile(profile)


@pytest.mark.parametrize("pid, decode, dispatch, rob, prf_int, prf_vec, lq, sq, l1d, l2", [
    ("intel_skylake", 5, 4, 224, 180, 168, 72, 56, 32, 256),
    ("intel_raptor_cove", 6, 6, 512, 280, 332, 192, 114, 48, 2048),
    ("amd_zen4", 4, 6, 320, 224, 192, 88, 64, 32, 1024),
    ("amd_zen5", 8, 8, 448, 240, 384, 64, 96, 48, 1024),
])
def test_profile_key_parameters(pid, decode, dispatch, rob, prf_int, prf_vec, lq, sq, l1d, l2):
    p = profile_loader.get_profile(pid)
    assert (p["frontend"]["decode_width"], p["frontend"]["dispatch_width"]) == (decode, dispatch)
    ooo = p["ooo"]
    assert (ooo["rob_entries"], ooo["prf_int_64"], ooo["prf_fp_vec"]) == (rob, prf_int, prf_vec)
    assert (ooo["load_queue"], ooo["store_queue"]) == (lq, sq)
    assert (p["memory"]["l1d"]["size_kib"], p["memory"]["l2"]["size_kib"]) == (l1d, l2)


@pytest.mark.parametrize("pid", PROFILE_IDS)
def test_class_throughputs_match_the_table(pid):
    classes = profile_loader.get_profile(pid)["instruction_classes"]
    measured = rows(arch_of(pid))
    for name, key in [("fp_fma", "VFMADD231PD (YMM, YMM, YMM)"), ("int_mul", "IMUL (R64, R64)"),
                      ("fp_add", "VADDPD (YMM, YMM, YMM)")]:
        assert classes[name]["rthroughput"] == measured[key]["tp_loop"]


# ---- uops.info tables -------------------------------------------------------

@pytest.mark.parametrize("arch", extractor.DEFAULT_ARCHS)
def test_table_header_and_order(arch):
    data = table(arch)
    assert data["arch"] == arch and data["schema_version"] == extractor.SCHEMA_VERSION
    assert re.fullmatch(r"[0-9a-f]{64}", data["source"]["sha256"])
    keys = [(r["mnemonic"], r["string"], r["iform"]) for r in data["instructions"]]
    assert len(keys) > 1000 and keys == sorted(keys)
    assert len(rows(arch)) == len(keys), "instruction strings must be unique"


@pytest.mark.parametrize("pid", PROFILE_IDS)
def test_ymm_fma_throughput(pid):
    row = rows(arch_of(pid))["VFMADD231PD (YMM, YMM, YMM)"]
    assert row["tp_loop"] == row["tp_unrolled"] == 0.5
    assert row["uops"] == 1 and row["width_bits"] == 256 and row["lat_max"] == 4


@pytest.mark.parametrize("arch, tp", [("ZEN4", 1.0), ("ZEN5", 0.5)])
def test_zmm_fma_throughput(arch, tp):
    assert rows(arch)["VFMADD231PD (ZMM, ZMM, ZMM)"]["tp_loop"] == tp


@pytest.mark.parametrize("arch, tp", [("SKL", 1.0), ("ZEN4", 1.0), ("ZEN5", 0.33)])
def test_imul_throughput(arch, tp):
    row = rows(arch)["IMUL (R64, R64)"]
    assert row["tp_loop"] == pytest.approx(tp, abs=0.02)
    assert row["lat_min"] == 3


def test_intel_port_msrom_and_unlamination_fields():
    skl = rows("SKL")
    load_op = skl["VFMADD231PD (YMM, YMM, M256)"]
    assert load_op["port_uops"] == {"p01": 1, "p23": 1}
    assert load_op["unlaminated"] is True and load_op["indexed"]["uops_retire_slots"] == 2
    assert skl["IMUL (R64, R64)"]["unlaminated"] is None  # no memory operand
    assert skl["DIV (R64)"]["msrom"] is True and skl["IMUL (R64, R64)"]["msrom"] is False
    assert rows("ZEN4")["IMUL (R64, R64)"]["msrom"] is None


def test_extractor_is_deterministic_and_skips_unmeasured(tmp_path):
    xml = tmp_path / "in.xml"
    xml.write_text(
        '<root date="2026-01-01"><extension name="BASE">'
        '<instruction asm="B" string="B (R64, M64)" iform="B_i" extension="BASE" isa-set="X">'
        '<operand width="64"/><operand width="64"/>'
        '<architecture name="SKL"><measurement TP_loop="0.50" TP_unrolled="0.55" uops="2" uops_MS="0" '
        'uops_retire_slots="1" ports="1*p01+1*p23" uops_indexed="2" uops_retire_slots_indexed="2">'
        '<latency start_op="2" target_op="1" cycles_addr="5" cycles_mem="3" cycles_mem_is_upper_bound="1"/>'
        '</measurement></architecture></instruction>'
        '<instruction asm="A" string="A" iform="A_i" extension="BASE" isa-set="X">'
        '<architecture name="SKL"><IACA TP="1.0"/></architecture></instruction>'
        '</extension></root>')
    for name in ("one", "two"):
        extractor.main(["--xml", str(xml), "--out", str(tmp_path / name), "--archs", "SKL"])
    first = (tmp_path / "one" / "SKL.json.gz").read_bytes()
    assert first == (tmp_path / "two" / "SKL.json.gz").read_bytes()
    data = json.loads(gzip.decompress(first))
    assert data["source"]["date"] == "2026-01-01"
    [row] = data["instructions"]
    assert row["operands"] == ["R64", "M64"] and row["unlaminated"] is True and row["msrom"] is False
    assert row["lat_min"] is None and row["latency"][0]["cycles_addr"] == 5


# ---- cross-compilation ------------------------------------------------------

needs_clang = pytest.mark.skipif(not x86_compiler.find_clang(), reason="clang++ not found")


@needs_clang
@pytest.mark.parametrize("pid", PROFILE_IDS)
def test_dot_product_compiles_to_x86(pid):
    profile = profile_loader.get_profile(pid)
    result = x86_compiler.compile_kernel(DOT, profile)
    assert f"-march={profile['isa']['mcpu']}" in result.cmd
    width = "zmm" if pid in ZEN_IDS else "ymm"  # clang's default for each target
    assert re.search(rf"vfmadd\d+pd\s.*%{width}", result.asm)
    assert ("%zmm" in result.asm) == (pid in ZEN_IDS)


@needs_clang
@pytest.mark.parametrize("pid", ZEN_IDS)
@pytest.mark.parametrize("extra", [(), ("-mavx512f",)])
def test_zen_zmm_with_avx512_flag_and_ymm_on_request(pid, extra):
    profile = profile_loader.get_profile(pid)
    assert re.search(r"vfmadd\d+pd\s.*%zmm", x86_compiler.compile_kernel(DOT, profile, extra).asm)
    narrow = x86_compiler.compile_kernel(DOT, profile, extra, vector_width=256).asm
    assert "%zmm" not in narrow and re.search(r"vfmadd\d+pd\s.*%ymm", narrow)


@needs_clang
@pytest.mark.skipif(not x86_compiler.find_llvm_mca(), reason="llvm-mca not found")
@pytest.mark.parametrize("pid", PROFILE_IDS)
def test_llvm_mca_reads_the_assembly(pid):
    profile = profile_loader.get_profile(pid)
    report = x86_compiler.mca(x86_compiler.compile_kernel(DOT, profile).asm, profile)
    assert "Total Cycles" in report


@pytest.mark.parametrize("pid, flag", [
    ("intel_raptor_cove", "-mavx512f"), ("intel_skylake", "-march=znver5"),
    ("amd_zen4", "--target=arm64-apple-macosx"),
])
def test_forbidden_flags(pid, flag):
    with pytest.raises(x86_compiler.ForbiddenFlagError):
        x86_compiler.compile_kernel(DOT, profile_loader.get_profile(pid), [flag])


def test_intel_profiles_refuse_512_bit():
    with pytest.raises(x86_compiler.ForbiddenFlagError):
        x86_compiler.compile_kernel(DOT, profile_loader.get_profile("intel_skylake"), vector_width=512)


@needs_clang
def test_standard_headers_come_only_from_the_shims():
    profile = profile_loader.get_profile("amd_zen4")
    assert x86_compiler.compile_kernel("#include <cstddef>\n" + DOT, profile).asm
    with pytest.raises(x86_compiler.CompileError):  # no sysroot, and no shim for this one
        x86_compiler.compile_kernel("#include <cstdio>\n" + DOT, profile)
