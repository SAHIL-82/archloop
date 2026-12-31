"""Kernels that used to be refused with "no vectorizer remarks", or were miscounted."""
import re
import subprocess
from pathlib import Path

import pytest

from simulators.engine import compare as mseries
from simulators.frontend import compiler_driver
from simulators.oryon import runner as oryon
from simulators.profiles.loader import get_profile
from simulators.tests.test_oryon_phase1 import needs_oryon_clang
from simulators.tests.test_phase1_m_series import needs_apple_sdk

pytestmark = needs_oryon_clang

SDX, M3, M4 = "oryon_x1e_80_100", "apple_m3_everest", "apple_m4_everest"
PROFILES = [SDX, pytest.param(M3, marks=needs_apple_sdk), pytest.param(M4, marks=needs_apple_sdk)]
INCLUDE = Path(__file__).resolve().parents[2] / "engine" / "include"


def _header(name):
    text = (INCLUDE / name).read_text()
    return text.replace("#pragma once", "").replace('#include "telemetry_types.hpp"', "")


# The int32 threshold benchmark kernel, un-inlined as the API submits it.
THRESHOLD = _header("telemetry_types.hpp") + _header("baseline_kernel.hpp").replace("inline ", "")

HEAD = "#include <arm_neon.h>\n#include <climits>\n#include <cstddef>\n#include <cstdint>\n"
SCALAR = HEAD + """
int64_t f(const int32_t* a, size_t n, int32_t t) {
  int64_t s = 0;
#pragma clang loop vectorize(disable) interleave(disable) unroll(disable)
  for (size_t i = 0; i < n; ++i) if (a[i] > t) s += a[i];
  return s;
}
"""

FOUR = """
  int32x4_t th = vdupq_n_s32(t), cnt = vdupq_n_s32(0); int64x2_t sum = vdupq_n_s64(0);
  %s {
    int32x4_t r = vld1q_s32(rd%s), v = vld1q_s32(vd%s);
    uint32x4_t m = vandq_u32(vtstq_s32(v, v), vcgtq_s32(r, th));
    cnt = vsubq_s32(cnt, vreinterpretq_s32_u32(m));
    sum = vpadalq_s32(sum, vandq_s32(r, vreinterpretq_s32_u32(m)));
  }
  out[0] = vaddvq_s32(cnt); out[1] = vaddvq_s64(sum);
"""
SIGNATURE = "void f(const int32_t* rd, const int32_t* vd, size_t n, int32_t t, int64_t* out) {"

KERNELS = {  # name -> (source, elements per iteration on Oryon, on M3 / M4)
    "indexed": (HEAD + SIGNATURE + FOUR % ("for (size_t i = 0; i + 4 <= n; i += 4)", " + i", " + i") + "}", 4, 4),
    "pointer_compare": (HEAD + SIGNATURE + "const int32_t* end = rd + (n & ~size_t(3));"
                        + FOUR % ("for (; rd < end; rd += 4, vd += 4)", "", "") + "}", 4, 4),
    "unrolled_by_hand": (HEAD + """
void f(const int32_t* a, size_t n, int32_t t, int64_t* out) {
  int32x4_t th = vdupq_n_s32(t), c0 = vdupq_n_s32(0), c1 = vdupq_n_s32(0);
  for (size_t i = 0; i + 8 <= n; i += 8) {
    c0 = vsubq_s32(c0, vreinterpretq_s32_u32(vcgtq_s32(vld1q_s32(a + i), th)));
    c1 = vsubq_s32(c1, vreinterpretq_s32_u32(vcgtq_s32(vld1q_s32(a + i + 4), th)));
  }
  out[0] = vaddvq_s32(vaddq_s32(c0, c1));
}""", 8, 8),
    # Clang unrolls this one twice for the M cores only.
    "vector_counted": (HEAD + """
void f(float* a, const float* b, int n) {
  for (int j = 0; j < n / 4; ++j) { vst1q_f32(a, vaddq_f32(vld1q_f32(a), vld1q_f32(b))); a += 4; b += 4; }
}""", 4, 8),
    "byte_offset": (HEAD + """
void f(uint8_t* a, const uint8_t* b, size_t n) {
  for (size_t i = 0; i + 16 <= n; i += 16) vst1q_u8(a + i, vaddq_u8(vld1q_u8(a + i), vld1q_u8(b + i)));
}""", 16, 16),
    "with_scalar_tail": (HEAD + """
int32_t f(const int32_t* a, size_t n, int32_t t) {
  int32x4_t th = vdupq_n_s32(t), mx = vdupq_n_s32(INT32_MIN);
  size_t i = 0;
  for (; i + 4 <= n; i += 4) { int32x4_t r = vld1q_s32(a + i); mx = vmaxq_s32(mx, vandq_s32(r, vreinterpretq_s32_u32(vcgtq_s32(r, th)))); }
  int32_t best = vmaxvq_s32(mx);
  for (; i < n; ++i) if (a[i] > t && a[i] > best) best = a[i];
  return best;
}""", 4, 4),
}


def _compare(profile):
    return oryon.compare if profile == SDX else mseries.compare


def _skip_unless_clang_unrolls(source, profile):
    """The loop stores one vector. Unrolling it adds a second store, and a third for the remainder."""
    asm = compiler_driver.compile_kernel(source, get_profile(profile)).asm
    if len(re.findall(r"\bst[rp]\s+q", asm)) == 1:
        version = subprocess.run([compiler_driver.find_clang(), "--version"], capture_output=True, text=True).stdout
        pytest.skip(f"needs a newer Clang: {version.splitlines()[0]} does not unroll this loop for M-series cores")


@pytest.mark.parametrize("profile", PROFILES)
def test_threshold_benchmark_kernel_is_modelled(profile):
    work = _compare(profile)(THRESHOLD, THRESHOLD, profile)["verification_card"]["work_per_iter"]
    assert work["original"] == work["optimized"] == (1 if profile == SDX else 8)


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("name", KERNELS)
def test_hand_written_neon_kernel_is_modelled(name, profile):
    source, on_oryon, on_apple = KERNELS[name]
    if name == "vector_counted" and profile != SDX:
        _skip_unless_clang_unrolls(source, profile)
    result = _compare(profile)(SCALAR, source, profile)
    assert result["optimized"]["elements_per_iter"] == (on_oryon if profile == SDX else on_apple)
    assert result["speedup"] > 0
