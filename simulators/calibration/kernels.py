"""The calibration kernels.

`source` is exactly what is both analysed by the model and compiled into the measured
binary (as its own translation unit). `driver()` supplies buffers and the repeat loop.
One "element" is the unit of `elements_per_call` and of `work_per_iter`.
"""
from dataclasses import dataclass

KIB, MIB = 1 << 10, 1 << 20


@dataclass(frozen=True)
class Kernel:
    name: str
    source: str
    declarations: str
    setup: str
    call: str
    elements_per_call: int
    flops_per_element: int
    group: str                      # "l1_compute" or "memory"
    work_per_iter: int = None       # None: read from compiler remarks
    working_set_bytes: int = None   # None: L1 resident
    pair: tuple = None              # (pair id, "baseline" | "optimized")
    trace_driver: str = None        # set: addresses come from the sandboxed native tracer

    def driver(self) -> str:
        return f"""#include <cstddef>
#include <cstdint>
#include "kpc_harness.h"
{self.declarations}
extern "C" void archloop_setup(void) {{
{self.setup}
}}
extern "C" void archloop_run(long reps) {{
    for (long r = 0; r < reps; ++r) {{
        __asm__ volatile("" ::: "memory");
        {self.call}
    }}
}}
extern "C" long archloop_elements(void) {{ return {self.elements_per_call}L; }}
"""


def _dot(accumulators: int) -> str:
    step = 4 * accumulators
    names = range(accumulators)
    declare = "\n".join(f"    float32x4_t s{k} = vdupq_n_f32(0);" for k in names)
    body = "\n".join(
        f"        s{k} = vfmaq_f32(s{k}, vld1q_f32(a + i + {4 * k}), vld1q_f32(b + i + {4 * k}));" for k in names)
    total = "s0"
    for k in range(1, accumulators):
        total = f"vaddq_f32({total}, s{k})"
    return f"""#include <arm_neon.h>
#include <cstddef>
float kernel(const float* __restrict a, const float* __restrict b, std::size_t n) {{
{declare}
    #pragma clang loop unroll(disable)
    for (std::size_t i = 0; i < n; i += {step}) {{
{body}
    }}
    return vaddvq_f32({total});
}}
"""


def _dot_kernel(name, accumulators, total_bytes, group, **extra):
    n = total_bytes // 8  # two float arrays
    return Kernel(
        name, _dot(accumulators),
        f"""float kernel(const float*, const float*, std::size_t);
static float a[{n}], b[{n}];
static volatile float sink;""",
        f"    for (std::size_t i = 0; i < {n}; ++i) {{ a[i] = 1.0f; b[i] = 0.5f; }}",
        f"sink = kernel(a, b, {n});", n, 2, group, work_per_iter=4 * accumulators, **extra)


SAXPY = """#include <cstddef>
void kernel(float* __restrict y, const float* __restrict x, float a, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) y[i] += a * x[i];
}
"""


def _saxpy_kernel(name, total_bytes, group, **extra):
    n = total_bytes // 8
    return Kernel(
        name, SAXPY,
        f"""void kernel(float*, const float*, float, std::size_t);
static float x[{n}], y[{n}];""",
        f"    for (std::size_t i = 0; i < {n}; ++i) {{ x[i] = 1.0f; y[i] = 0.0f; }}",
        f"kernel(y, x, 1e-7f, {n});", n, 2, group, **extra)


FOUR_PASS_UNBLOCKED = """#include <cstddef>
void kernel(float* __restrict y, const float* __restrict x, float a, std::size_t n) {
    for (int pass = 0; pass < 4; ++pass)
        for (std::size_t i = 0; i < n; ++i) y[i] = y[i] * a + x[i];
}
"""

FOUR_PASS_BLOCKED = """#include <cstddef>
void kernel(float* __restrict y, const float* __restrict x, float a, std::size_t n) {
    constexpr std::size_t block = 4096;
    for (std::size_t start = 0; start < n; start += block) {
        const std::size_t end = start + block < n ? start + block : n;
        for (int pass = 0; pass < 4; ++pass)
            for (std::size_t i = start; i < end; ++i) y[i] = y[i] * a + x[i];
    }
}
"""


def _four_pass_kernel(name, source, role):
    n = 4 * MIB  # 16 MiB per array
    declarations = f"""void kernel(float*, const float*, float, std::size_t);
static float x[{n}], y[{n}];"""
    trace_driver = f"""#include <cstddef>
{declarations}
void archloop_run() {{ kernel(y, x, 0.5f, {n}); }}
"""
    return Kernel(
        name, source, declarations,
        f"    for (std::size_t i = 0; i < {n}; ++i) {{ x[i] = 1.0f; y[i] = 0.0f; }}",
        f"kernel(y, x, 0.5f, {n});", 4 * n, 2, "memory",
        working_set_bytes=32 * MIB, pair=("four_pass", role), trace_driver=trace_driver)


GEMM_N = 96

GEMM_NAIVE = """#include <cstddef>
void kernel(float* __restrict c, const float* __restrict a, const float* __restrict b, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) {
            float s = 0;
            for (std::size_t k = 0; k < n; ++k) s += a[i * n + k] * b[k * n + j];
            c[i * n + j] = s;
        }
}
"""


def _gemm_tiled() -> str:
    cells = [(r, v) for r in range(4) for v in range(4)]
    declare = "\n".join(f"            float32x4_t c{r}{v} = vdupq_n_f32(0);" for r, v in cells)
    load_b = "\n".join(f"                const float32x4_t b{v} = vld1q_f32(b + k * n + j + {4 * v});"
                       for v in range(4))
    load_a = "\n".join(f"                const float32x4_t a{r} = vld1q_dup_f32(a + (i + {r}) * n + k);"
                       for r in range(4))
    update = "\n".join(f"                c{r}{v} = vfmaq_f32(c{r}{v}, b{v}, a{r});" for r, v in cells)
    store = "\n".join(f"            vst1q_f32(c + (i + {r}) * n + j + {4 * v}, c{r}{v});" for r, v in cells)
    return f"""#include <arm_neon.h>
#include <cstddef>
// n must be a multiple of 16.
void kernel(float* __restrict c, const float* __restrict a, const float* __restrict b, std::size_t n) {{
    for (std::size_t i = 0; i < n; i += 4)
        for (std::size_t j = 0; j < n; j += 16) {{
{declare}
            #pragma clang loop unroll(disable)
            for (std::size_t k = 0; k < n; ++k) {{
{load_b}
{load_a}
{update}
            }}
{store}
        }}
}}
"""


def _gemm_kernel(name, source, role, **extra):
    cells = GEMM_N * GEMM_N
    return Kernel(
        name, source,
        f"""void kernel(float*, const float*, const float*, std::size_t);
static float a[{cells}], b[{cells}], c[{cells}];""",
        f"    for (std::size_t i = 0; i < {cells}; ++i) {{ a[i] = 1.0f; b[i] = 0.5f; }}",
        f"kernel(c, a, b, {GEMM_N});", GEMM_N ** 3, 2, "l1_compute", pair=("gemm", role), **extra)


STENCIL = """#include <cstddef>
void kernel(float* __restrict y, const float* __restrict x, float l, float m, float r, std::size_t n) {
    for (std::size_t i = 1; i + 1 < n; ++i) y[i] = l * x[i - 1] + m * x[i] + r * x[i + 1];
}
"""


def _stencil_kernel(name, total_bytes, group, **extra):
    n = total_bytes // 8
    return Kernel(
        name, STENCIL,
        f"""void kernel(float*, const float*, float, float, float, std::size_t);
static float x[{n}], y[{n}];""",
        f"    for (std::size_t i = 0; i < {n}; ++i) x[i] = 1.0f;",
        f"kernel(y, x, 0.25f, 0.5f, 0.25f, {n});", n - 2, 5, group, **extra)


NODES = 512  # one 64-byte node per line: 32 KiB

PTR_CHASE = """#include <cstddef>
struct Node { Node* next; char pad[56]; };
Node* kernel(Node* p, std::size_t hops) {
    #pragma clang loop unroll(disable)
    for (std::size_t i = 0; i < hops; ++i) p = p->next;
    return p;
}
"""

# A random single cycle, so no stride or value predictor can follow it.
PTR_CHASE_KERNEL = Kernel(
    "ptr_chase_l1", PTR_CHASE,
    f"""struct Node {{ Node* next; char pad[56]; }};
Node* kernel(Node*, std::size_t);
alignas(64) static Node nodes[{NODES}];
static Node* volatile sink;""",
    f"""    static std::size_t order[{NODES}];
    std::uint64_t state = 0x9E3779B97F4A7C15ull;
    for (std::size_t i = 0; i < {NODES}; ++i) order[i] = i;
    for (std::size_t i = {NODES} - 1; i > 0; --i) {{
        state ^= state << 13; state ^= state >> 7; state ^= state << 17;
        const std::size_t j = state % (i + 1), t = order[i];
        order[i] = order[j]; order[j] = t;
    }}
    for (std::size_t i = 0; i < {NODES}; ++i) nodes[order[i]].next = &nodes[order[(i + 1) % {NODES}]];""",
    f"sink = kernel(&nodes[0], {NODES});", NODES, 0, "l1_compute", work_per_iter=1)

INT_ITERS = 4096

# Both do eight register-register ALU ops per iteration. The empty asm keeps the compiler
# from folding or vectorizing them and emits nothing.
INT_CHAIN = """#include <cstddef>
#include <cstdint>
std::uint64_t kernel(std::uint64_t x, const std::uint64_t* k, std::size_t n) {
    const std::uint64_t k0 = k[0], k1 = k[1], k2 = k[2], k3 = k[3], k4 = k[4], k5 = k[5], k6 = k[6], k7 = k[7];
    #pragma clang loop unroll(disable)
    for (std::size_t i = 0; i < n; ++i) {
        x += k0; x ^= k1; x += k2; x ^= k3; x += k4; x ^= k5; x += k6; x ^= k7;
        __asm__ volatile("" : "+r"(x));
    }
    return x;
}
"""

INT_ILP = """#include <cstddef>
#include <cstdint>
std::uint64_t kernel(std::uint64_t x, const std::uint64_t* k, std::size_t n) {
    const std::uint64_t k0 = k[0], k1 = k[1], k2 = k[2], k3 = k[3], k4 = k[4], k5 = k[5], k6 = k[6], k7 = k[7];
    std::uint64_t a = x, b = x, c = x, d = x, e = x, f = x, g = x, h = x;
    #pragma clang loop unroll(disable)
    for (std::size_t i = 0; i < n; ++i) {
        a += k0; b ^= k1; c += k2; d ^= k3; e += k4; f ^= k5; g += k6; h ^= k7;
        __asm__ volatile("" : "+r"(a), "+r"(b), "+r"(c), "+r"(d), "+r"(e), "+r"(f), "+r"(g), "+r"(h));
    }
    return a ^ b ^ c ^ d ^ e ^ f ^ g ^ h;
}
"""


def _int_kernel(name, source, role):
    return Kernel(
        name, source,
        """std::uint64_t kernel(std::uint64_t, const std::uint64_t*, std::size_t);
static std::uint64_t k[8] = {3, 5, 7, 11, 13, 17, 19, 23};
static volatile std::uint64_t sink;""",
        "    sink = 1;",
        f"sink = kernel(sink, k, {INT_ITERS});", 8 * INT_ITERS, 0, "l1_compute",
        work_per_iter=8, pair=("scalar_int", role))


KERNELS = (
    _dot_kernel("dot_k4_l1", 4, 32 * KIB, "l1_compute", pair=("dot", "baseline")),
    _dot_kernel("dot_k8_l1", 8, 32 * KIB, "l1_compute", pair=("dot", "optimized")),
    _dot_kernel("dot_k8_l2", 8, 4 * MIB, "memory", working_set_bytes=4 * MIB),
    _dot_kernel("dot_k8_dram", 8, 64 * MIB, "memory", working_set_bytes=64 * MIB),
    _saxpy_kernel("saxpy_l1", 32 * KIB, "l1_compute"),
    _saxpy_kernel("saxpy_dram", 64 * MIB, "memory", working_set_bytes=64 * MIB),
    _four_pass_kernel("four_pass_unblocked_32m", FOUR_PASS_UNBLOCKED, "baseline"),
    _four_pass_kernel("four_pass_blocked_32m", FOUR_PASS_BLOCKED, "optimized"),
    _gemm_kernel("gemm_naive_l1", GEMM_NAIVE, "baseline"),
    _gemm_kernel("gemm_tiled_l1", _gemm_tiled(), "optimized", work_per_iter=64),
    _stencil_kernel("stencil_1d_l1", 32 * KIB, "l1_compute"),
    _stencil_kernel("stencil_1d_l2", 1 * MIB, "memory", working_set_bytes=1 * MIB),
    PTR_CHASE_KERNEL,
    _int_kernel("scalar_int_chain", INT_CHAIN, "baseline"),
    _int_kernel("scalar_int_ilp", INT_ILP, "optimized"),
)


def get_kernel(name: str) -> Kernel:
    for kernel in KERNELS:
        if kernel.name == name:
            return kernel
    raise KeyError(f"unknown calibration kernel {name!r}; have {[k.name for k in KERNELS]}")
