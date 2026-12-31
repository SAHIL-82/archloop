"""Nested loops, several transformed loops and unproved element counts degrade with a disclosure.

They used to be refused (HTTP 422). Compile errors, calls inside the hot loop, pointer chasing and
hand-written SIMD whose lanes cannot be proved are still refused.
"""
import shutil

import pytest

from simulators.engine import compare as mseries
from simulators.frontend import aarch64_parser, compiler_driver
from simulators.oryon import runner as oryon
from simulators.profiles.loader import get_profile
from simulators.x86 import runner as x86
from simulators.tests.test_oryon_phase1 import needs_oryon_clang
from simulators.tests.test_phase1_m_series import needs_apple_sdk
from simulators.x86 import x86_compiler

pytestmark = [pytest.mark.skipif(not (x86_compiler.find_clang() and shutil.which("clang++")),
                                 reason="clang++ not available"), needs_oryon_clang]

M4, ZEN4, SKYLAKE, RAPTOR, ORYON = ("apple_m4_everest", "amd_zen4", "intel_skylake", "intel_raptor_cove",
                                    "oryon_x1e_80_100")
MIB = 1 << 20

STENCIL = """#include <cstddef>
void blur(float* __restrict out, const float* __restrict in, std::size_t rows, std::size_t cols) {
    for (std::size_t r = 1; r + 1 < rows; ++r)
        for (std::size_t c = 1; c + 1 < cols; ++c)
            out[r * cols + c] = 0.25f * (in[(r - 1) * cols + c] + in[(r + 1) * cols + c]
                                         + in[r * cols + c - 1] + in[r * cols + c + 1]);
}
"""
TWO_LOOPS = """#include <cstddef>
float normalize(float* __restrict a, std::size_t n) {
    float s = 0;
    for (std::size_t i = 0; i < n; ++i) s += a[i] * a[i];
    float inv = 1.0f / (s + 1e-6f);
    for (std::size_t i = 0; i < n; ++i) a[i] *= inv;
    return s;
}
"""
RUNTIME_STRIDE = """#include <cstddef>
long walk(const long* p, std::size_t n, std::size_t step) {
    long s = 0;
    for (std::size_t i = 0; i < n; i += step) s += p[i];
    return s;
}
"""
CALL = """#include <cstddef>
#include <cmath>
void f(float* a, std::size_t n) { for (std::size_t i = 0; i < n; ++i) a[i] = std::sin(a[i]); }
"""
# The shape of the SoA aggregate benchmark: 8 elements per source iteration, vectorized across iterations.
STRIDE8 = """#include <cstddef>
#include <cstdint>
std::int64_t agg(const std::int32_t* __restrict rd, const std::int32_t* __restrict vd, std::size_t n,
                 std::int32_t t) {
    std::int64_t sum = 0;
    std::size_t i = 0;
    for (; i + 7 < n; i += 8)
        for (int k = 0; k < 8; ++k) sum += static_cast<std::int64_t>(rd[i + k]) * ((vd[i + k] != 0) & (rd[i + k] > t));
    return sum;
}
"""
STRIDED_SIMD = """typedef double v4 __attribute__((vector_size(32)));
void f(v4* __restrict a, long n) {
    #pragma clang loop unroll(disable)
    for (long i = 0; i < n; ++i) a[3 * i] += a[3 * i]; }"""

ENGINES = {M4: mseries, ZEN4: x86, SKYLAKE: x86, ORYON: oryon}
APPLE_M4 = pytest.param(M4, marks=needs_apple_sdk)
EVERY_ENGINE = [APPLE_M4, ZEN4, SKYLAKE, ORYON]


def codes(result):
    return {note["code"] for note in result["approximations"]}


@pytest.mark.parametrize("profile", EVERY_ENGINE)
def test_nested_loop_is_simulated_as_its_innermost_loop_with_a_disclosure(profile):
    result = ENGINES[profile].compare(STENCIL, STENCIL, profile, working_set_bytes=4 * MIB)
    nested = [n for n in result["approximations"] if n["code"] == "NESTED_LOOP"]
    assert nested and nested[0]["severity"] == "warning" and nested[0]["side"] == "both"
    assert nested[0]["message"] == ("Nested loop: simulated innermost hot loop; "
                                    "outer-loop tiling order is approximated")
    assert result["speedup"] == pytest.approx(1.0)


@pytest.mark.parametrize("profile", [APPLE_M4, ORYON])
def test_several_transformed_loops_pick_the_hot_one(profile):
    result = ENGINES[profile].compare(TWO_LOOPS, TWO_LOOPS, profile)
    assert "MULTIPLE_LOOPS" in codes(result)
    assert result["verification_card"]["work_per_iter"]["original"] > 1


@needs_apple_sdk
def test_hot_loop_lines_come_from_the_line_tables():
    profile = get_profile(M4)
    compiled = compiler_driver.compile_kernel(TWO_LOOPS, profile, extra_flags=mseries.ANALYSIS_FLAGS)
    loop = aarch64_parser.hot_loop(aarch64_parser.parse_asm(compiled.asm, profile))
    assert mseries.hot_loop_lines(compiled.asm, loop) <= {4, 6}
    assert mseries.hot_loop_lines(compiled.asm, loop)
    assert mseries.hot_loop_lines("ldr x0, [x1]", loop) == set()


@pytest.mark.parametrize("profile", [APPLE_M4, ORYON])
def test_a_register_stride_falls_back_to_l1_and_says_so(profile):
    result = ENGINES[profile].compare(RUNTIME_STRIDE, RUNTIME_STRIDE, profile, working_set_bytes=4 * MIB)
    assert {"memory_model_skipped", "PER_ITERATION_ESTIMATE"} <= codes(result)
    assert "all data in L1" in result["verification_card"]["calibration_note"]
    assert result["verification_card"]["work_per_iter"]["source"] == ["assumed", "assumed"]


@pytest.mark.parametrize("profile", [ZEN4, SKYLAKE])
def test_x86_scalar_loop_with_an_unproved_count_is_a_per_iteration_estimate(profile):
    result = x86.compare(RUNTIME_STRIDE, RUNTIME_STRIDE, profile, working_set_bytes=4 * MIB)
    assert "PER_ITERATION_ESTIMATE" in codes(result)
    assert result["verification_card"]["directional_confidence"] != "High"
    assert any(n["message"].startswith(mseries.PER_ITERATION) for n in result["approximations"])


def test_an_assumed_count_caps_confidence():
    assert mseries.confidence(3.0) == "High"
    assert mseries.confidence(3.0, assumed=True) == "Medium"
    assert mseries.confidence(1.01, assumed=True) == "WithinNoise"


@pytest.mark.parametrize("profile, lanes", [(ZEN4, 64), (SKYLAKE, 64), (RAPTOR, 64)])
def test_x86_reads_the_lanes_of_a_loop_vectorized_across_source_iterations(profile, lanes):
    # The remark says "width 4/8", which counts source iterations of an `i += 8` loop, not elements.
    side = x86.simulate_kernel(STRIDE8, profile, working_set_bytes=MIB)
    assert side["elements_per_iter"] == lanes


@pytest.mark.parametrize("profile", EVERY_ENGINE)
def test_a_call_in_the_hot_loop_is_still_refused(profile):
    with pytest.raises(ValueError, match="call"):
        ENGINES[profile].compare(CALL, CALL, profile, working_set_bytes=MIB)


def test_simd_with_unprovable_lanes_still_needs_the_count():
    with pytest.raises(mseries.WorkUnknown, match="work_per_iter"):
        x86.compare(STRIDED_SIMD, STRIDED_SIMD, SKYLAKE)
    assert x86.compare(STRIDED_SIMD, STRIDED_SIMD, SKYLAKE, work_per_iter=(4, 4))["speedup"] == 1.0
