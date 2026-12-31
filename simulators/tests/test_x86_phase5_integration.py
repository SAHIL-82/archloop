"""Phase 5: the x86-64 profiles through the public /api/simulator endpoints. Nothing is executed."""
import json
import shutil
import sys
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / "backend"))

from fastapi.testclient import TestClient  # noqa: E402

from main import app  # noqa: E402
from simulators.engine import compare as mseries  # noqa: E402
from simulators.tests.test_phase1_m_series import needs_apple_sdk  # noqa: E402
from simulators.x86 import asm_parser, cache_sim, profile_loader, runner, x86_compiler  # noqa: E402

client = TestClient(app)
pytestmark = pytest.mark.skipif(not (x86_compiler.find_clang() and shutil.which("clang++")),
                                reason="clang++ not available")

X86 = ["amd_zen4", "amd_zen5", "intel_raptor_cove", "intel_skylake"]
APPLE = ["apple_m1_firestorm", "apple_m3_everest", "apple_m4_everest"]
M3 = "apple_m3_everest"
BADGE = "Model Estimate — Uncalibrated"
X86_KEYS = {"arch", "calibration_badge", "advisories", "hazards", "cache"}
INCLUDE = ROOT / "engine" / "include"
TRACE_SCHEMA = Draft202012Validator(json.loads((ROOT / "simulators/schemas/sim_trace.schema.json").read_text()))

HYPOT = """#include <cstddef>
#include <cstdint>
#include <cmath>
void kernel(float* __restrict out, const float* __restrict x, std::int32_t n) {
    for (std::size_t i = 0; i < static_cast<std::size_t>(n); ++i) out[i] = std::sqrt(x[i] * x[i] + 1.0f);
}
"""
SAXPY = """#include <cstddef>
void kernel(float* __restrict y, const float* __restrict x, float a, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) y[i] += a * x[i];
}
"""
CHASE = """#include <cstddef>
std::size_t kernel(const std::size_t* next, std::size_t n) {
    std::size_t p = 0;
    for (std::size_t i = 0; i < n; ++i) p = next[p];
    return p;
}
"""


@pytest.fixture(autouse=True)
def _no_local_calibration_report(tmp_path, monkeypatch):
    monkeypatch.setenv("ARCHLOOP_CALIBRATION_REPORT", str(tmp_path / "absent.json"))


def post(endpoint, **body):
    response = client.post(f"/api/simulator/{endpoint}", json=body)
    return response.status_code, response.json()


def test_profiles_list_every_processor_with_provenance():
    body = client.get("/api/simulator/profiles").json()
    assert [f["name"] for f in body["families"]] == ["Apple Silicon", "Intel / AMD x86-64", "Snapdragon X Elite",
                                                     "Reference"]
    assert body["coming_soon"] == ["Mobile ARM"]
    families = {f["name"]: f["profiles"] for f in body["families"]}
    assert [p["id"] for p in families["Apple Silicon"]] == APPLE
    assert [p["id"] for p in families["Intel / AMD x86-64"]] == X86
    assert sum(len(v) for v in families.values()) == 9
    for p in families["Intel / AMD x86-64"]:
        assert (p["isa"], p["arch_group"], p["calibration_status"]) == ("x86_64", "x86_64", "estimated")
        assert p["calibration"] is None and "uncalibrated" in p["provenance"]
    for p in families["Apple Silicon"]:
        assert (p["isa"], p["arch_group"], p["calibration_status"]) == ("aarch64", "apple_silicon", "mixed")
        assert "uops.info" not in p["provenance"]


@pytest.mark.parametrize("profile_id", X86)
def test_run_compare_and_trace(profile_id):
    status, run = post("run", profile_id=profile_id, cpp_code=HYPOT, working_set_bytes=32 << 10)
    assert status == 200, run
    assert run["arch"] == "x86_64" and run["calibration_badge"] == BADGE
    assert run["timeline"]["events"] and run["ports"] and run["roofline"]["regime"] and run["cache"]
    assert isinstance(run["advisories"], list) and run["cycles_per_element"] > 0

    status, body = post("compare", profile_id=profile_id, original_cpp=SAXPY, optimized_cpp=SAXPY,
                        working_set_bytes=4 << 20, include_trace=True)
    assert status == 200, body
    assert X86_KEYS <= set(body) and body["calibration_badge"] == BADGE
    assert body["direction"] == "same" and body["cyclone_baseline_comparison"] is None
    assert set(body["pipelines"]) == set(body["roofline"]) == set(body["hazards"]) == {"before", "after"}
    TRACE_SCHEMA.validate(body["trace"])
    assert body["trace"]["header"]["profile"] == profile_id


@pytest.mark.parametrize("profile_id", X86)
@pytest.mark.parametrize("working_set", [32 << 10, 64 << 20])
def test_archloops_own_kernels_compare_on_every_x86_target(profile_id, working_set):
    status, body = post("compare", profile_id=profile_id, working_set_bytes=working_set,
                        original_cpp=(INCLUDE / "baseline_kernel.hpp").read_text(),
                        optimized_cpp=(INCLUDE / "candidate_kernel.hpp").read_text())
    assert status == 200, body
    assert body["entry"] == {"original": "baseline_kernel", "optimized": "run_candidate_soa"}
    skipped = [a for a in body["advisories"] if a["kind"] == "memory_model_skipped"]
    if skipped:  # a working set that was not modelled must be said first, and in the card's warnings
        assert body["advisories"][0] == skipped[0] and skipped[0]["severity"] == "warning"
        assert body["memory_warnings"][0] == skipped[0]["message"]
        assert body["cache"] == {"before": None, "after": None} and "all data in L1" in body["calibration_note"]
    else:
        assert body["cache"]["before"] and body["cache"]["after"]


def test_data_dependent_addresses_are_still_refused():
    status, body = post("run", profile_id="amd_zen5", cpp_code=CHASE, working_set_bytes=64 << 20, work_per_iter=1)
    assert status == 422 and "cannot model" in body["error"], body


def test_a_computed_address_is_told_apart_from_a_loaded_one():
    profile = profile_loader.get_profile("amd_zen5")

    def streams(body):
        source = f".intel_syntax noprefix\nf:\n.L1:\n{body}\n    dec rcx\n    jne .L1\n    ret\n"
        loop = asm_parser.hot_loop(asm_parser.parse(source, profile), profile)
        return cache_sim.streams_from_loop(loop, 1 << 20)

    with pytest.raises(cache_sim.AddressUnderivable):
        streams("    imul rax, rdx\n    mov rbx, qword ptr [rsi + rax]")
    with pytest.raises(cache_sim.TraceUnknown) as chased:
        streams("    mov rax, qword ptr [rax]")
    assert not isinstance(chased.value, cache_sim.AddressUnderivable)


def test_a_backward_jump_to_exit_code_is_not_a_loop():
    profile = profile_loader.get_profile("intel_skylake")
    source = (".intel_syntax noprefix\nf:\n    test rdi, rdi\n    jne .L2\n.L1:\n    mov eax, 1\n    ret\n"
              ".L2:\n    add eax, 1\n    dec rdi\n    jne .L2\n    cmp eax, 3\n    je .L1\n    ret\n")
    loops = asm_parser.find_loops(asm_parser.parse(source, profile))
    assert [loop.label for loop in loops] == [".L2"]


ALLOWED = ["algorithm", "array", "climits", "cmath", "cstddef", "cstdint", "cstring", "limits", "numeric",
           "type_traits", "vector"]
USES_EVERY_HEADER = "".join(f"#include <{h}>\n" for h in ALLOWED) + """
float use(const float* a, std::size_t n) {
    std::vector<float> v(n);
    std::array<float, 4> acc{};
    std::memcpy(v.data(), a, n * sizeof(float));
    static_assert(std::is_same_v<std::int32_t, int>);
    static_assert(std::numeric_limits<std::int64_t>::max() == INT64_MAX && INT_MAX > 0);
    static_assert(std::numeric_limits<std::uint8_t>::max() == 255);
    for (std::size_t i = 0; i < n; ++i) acc[i & 3] += std::max(std::fabs(v[i]), 1.0f);
    return std::accumulate(acc.begin(), acc.end(), 0.0f);
}
"""


@pytest.mark.parametrize("profile_id", X86)
def test_every_allowed_header_cross_compiles(profile_id):
    profile = profile_loader.get_profile(profile_id)
    assert x86_compiler.compile_kernel(USES_EVERY_HEADER, profile, syntax="intel").asm


def test_a_missing_library_member_is_a_compile_error_not_a_guess():
    code = ("#include <algorithm>\n#include <cstddef>\n"
            "void kernel(float* a, std::size_t n) { std::stable_sort(a, a + n); }\n")
    status, body = post("run", profile_id="intel_skylake", cpp_code=code)
    assert status == 422 and "compile failed" in body["error"], body


def test_the_apple_compile_does_not_see_the_shims():
    from simulators.frontend import compiler_driver

    assert "freestanding_inc" not in Path(compiler_driver.__file__).read_text()


ALIAS = """#include <cstddef>
void kernel(float* __restrict a, const float* __restrict b, float* __restrict c, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
        a[i + 1024] = b[i];
        c[i] = a[i] + 1.0f;
    }
}
"""


@pytest.mark.parametrize("profile_id", X86)
def test_4k_aliasing_reaches_the_api_with_its_fix(profile_id):
    status, body = post("run", profile_id=profile_id, cpp_code=ALIAS, working_set_bytes=32 << 10)
    assert status == 200, body
    note = next(a for a in body["advisories"] if a["kind"] == "alias_4k")
    assert note["severity"] == "warning" and note["cycles"] == 5 and note["fix"]
    assert any(h["kind"] == "alias_4k" for h in body["hazards"])


def test_tlb_and_avx512_advisories_reach_the_api():
    status, body = post("run", profile_id="intel_raptor_cove", cpp_code=SAXPY, working_set_bytes=64 << 20)
    assert status == 200, body
    by_kind = {a["kind"]: a for a in body["advisories"]}
    assert "huge pages" in by_kind["tlb_reach"]["fix"] and "avx512_unavailable" in by_kind
    status, body = post("run", profile_id="amd_zen5", cpp_code=SAXPY, working_set_bytes=32 << 10)
    assert status == 200, body
    assert not {"tlb_reach", "avx512_unavailable", "unlamination"} & {a["kind"] for a in body["advisories"]}


# ---- Apple Silicon is unchanged ------------------------------------------------

@needs_apple_sdk
def test_apple_run_is_exactly_the_m_series_engine():
    status, body = post("run", profile_id=M3, cpp_code=SAXPY, working_set_bytes=4 << 20)
    assert status == 200, body
    direct = mseries.simulate_kernel(SAXPY, M3, working_set_bytes=4 << 20)
    assert body == json.loads(json.dumps({**direct, "entry": None}))
    assert not {"arch", "calibration_badge", "advisories", "hazards"} & set(body)


@needs_apple_sdk
def test_apple_compare_keeps_its_keys_and_values():
    status, body = post("compare", profile_id=M3, original_cpp=SAXPY, optimized_cpp=SAXPY)
    assert status == 200, body
    assert set(body) == {
        "profile", "mode", "speedup_range", "speedup_band_pct", "speedup_band_source", "directional_confidence",
        "direction", "bottleneck_before", "bottleneck_after", "cyclone_baseline_comparison", "calibration_summary",
        "calibration_note", "functional_status", "memory_warnings", "roofline", "entry", "pipelines", "warnings"}
    direct = mseries.compare(SAXPY, SAXPY, M3)
    assert body["pipelines"] == json.loads(json.dumps(direct["pipelines"]))
    assert body["cyclone_baseline_comparison"] == direct["verification_card"]["cyclone_comparison"]
    status, traced = post("compare", profile_id=M3, original_cpp=SAXPY, optimized_cpp=SAXPY, include_trace=True)
    assert status == 200, traced
    TRACE_SCHEMA.validate(traced.pop("trace"))
    assert traced == body


def x86_loop(*lines):
    """The hot loop of hand-written Intel-syntax assembly, laid out as given."""
    asm = "\n".join(["f:", *lines, "ret"])
    return asm_parser.find_loops(asm_parser.parse(asm, profile_loader.get_profile("intel_skylake")))[0]


def counted(*body, step=4):
    return x86_loop(".LBB0_1:", *body, f"add rbx, {step}", "cmp rbx, r9", "jb .LBB0_1")


# Cut down from an `i += 4` aggregate that Clang SLP-vectorized.
SLP = ("vmovdqu xmm2, xmmword ptr [rdi + 4*rbx]", "vpcmpgtd xmm4, xmm2, xmm0")
TAIL_REMARK = "k.cpp:9:5: remark: unrolled loop by a factor of 2 with run-time trip count [-Rpass=loop-unroll]\n"


@pytest.mark.parametrize("remarks", ["", TAIL_REMARK, TAIL_REMARK + TAIL_REMARK.replace(":9:", ":3:")])
def test_x86_stride_of_unrolled_slp_loop_beats_remarks_about_other_loops(remarks):
    assert runner.work_per_iteration(counted(*SLP), remarks) == (4, "loop counter")


@pytest.mark.parametrize("body, step", [
    (("shl rax, 4", "vpaddd xmm1, xmm1, xmmword ptr [rax]"), 4),        # address moves unclearly
    (("vpaddd ymm1, ymm1, ymmword ptr [rdi + 8*rbx]",), 4),             # 8 B per step is fine ...
    (("vpaddd xmm1, xmm1, xmmword ptr [rdi + 8*rbx]", "add rdi, 32"), 2),  # ... 24 B is not
    (("vpaddd xmm1, xmm1, xmm0",), 4),                                  # nothing to check against
    (("vpaddd xmm1, xmm1, xmmword ptr [rdi + 4*rbx]",), 1),             # counter counts vectors
])
def test_x86_stride_refuses_untrustworthy_counters(body, step):
    loop = counted(*body, step=step)
    if body[0].startswith("vpaddd ymm1"):
        assert runner.work_per_iteration(loop, "") == (4, "loop counter")
        return
    with pytest.raises(mseries.WorkUnknown, match="no vectorizer remarks"):
        runner.work_per_iteration(loop, "")


def test_x86_byte_offset_counter_is_read_from_the_simd_lanes():
    # The counter counts bytes, so it is not the element count; the 16 bytes of 4 byte lanes are.
    loop = counted("vpaddd xmm1, xmm1, xmmword ptr [rdi + rbx]", step=16)
    assert runner.work_per_iteration(loop, "") == (4, "SIMD lanes")


def test_x86_rotated_loop_outranks_its_scalar_tail():
    loop = x86_loop(
        "jmp .LBB0_2",
        ".LBB0_1:                                # in Loop: Header=BB0_2 Depth=1",
        "add rbx, 4", "cmp rbx, r9", "jae .LBB0_3",
        ".LBB0_2:                                # =>This Inner Loop Header: Depth=1",
        *SLP, "jmp .LBB0_1",
        ".LBB0_3:                                # =>This Inner Loop Header: Depth=1",
        "add eax, dword ptr [rdi + 4*rbx]", "inc rbx", "cmp rbx, rdx", "jne .LBB0_3")
    assert loop.label == ".LBB0_1" and loop.depth == 1


def test_x86_stride_from_index_register_when_a_down_counter_closes_the_loop():
    loop = x86_loop(".LBB0_1:", "vmovdqu xmm1, xmmword ptr [rbp + 4*rbx]",
                    "vmovdqu xmm2, xmmword ptr [rbp + 4*rbx + 16]", "add rbx, 8", "add r15, -2", "jne .LBB0_1")
    assert runner.work_per_iteration(loop, "") == (8, "loop counter")


@pytest.mark.parametrize("extra, kind", [
    ([], cache_sim.AddressUnderivable),                           # a spilled pointer, reloaded
    (["mov qword ptr [rsp - 8], rax"], cache_sim.TraceUnknown),   # the slot changes: pointer chasing
])
def test_x86_stack_reload_is_not_pointer_chasing(extra, kind):
    loop = x86_loop(".LBB0_1:", "mov rax, qword ptr [r11 + 4*rbx]", "mov r11, qword ptr [rsp - 8]", *extra,
                    "add rbx, 4", "cmp rbx, r9", "jb .LBB0_1")
    with pytest.raises(cache_sim.TraceUnknown) as error:
        cache_sim.streams_from_loop(loop, 1 << 20)
    assert type(error.value) is kind
