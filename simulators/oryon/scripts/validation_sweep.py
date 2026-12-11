"""Cross-chip validation sweep: representative kernels through the public engines, as one table.

    python3 -m simulators.oryon.scripts.validation_sweep

Oryon rows exercise each regime and hazard badge. The same portable kernels also run on Apple and x86
profiles. Every figure is a model estimate; nothing is executed or measured on hardware.

`floor` is Oryon's largest throughput bound in cycles per iteration. A `!` marks a row where the cycle
simulation ran faster than that bound: treat its time as optimistic.
"""
from simulators.engine import compare
from simulators.oryon import engine, runner
from simulators.x86 import runner as x86

ORYON = "snapdragon-x-elite"
OTHERS = ("apple_m3_everest", "apple_m4_everest", "amd_zen4", "intel_skylake")
L1, L2, DRAM = 32 << 10, 4 << 20, 24 << 20  # DRAM: past the 12 MB L2 plus the 6 MB SLC
NEON = "#include <arm_neon.h>\n"
BELOW_FLOOR = 0.97

DOT = "float f(const float* a, const float* b, long n) { float s = 0; for (long i = 0; i < n; ++i) s += a[i] * b[i]; return s; }"
SCALAR_DOT = DOT.replace("for (", "\n#pragma clang loop vectorize(disable) interleave(disable) unroll(disable)\nfor (")
REUSED_FMA = """void f(float* __restrict y, const float* x, float a, long n) {
    for (long i = 0; i < n; ++i) {
        float v = x[i];
        v = v * a + 1.0f; v = v * v + a; v = v * v + 2.0f; v = v * v + a; v = v * v + 3.0f;
        y[i] = v;
    }
}"""
SAXPY = "void f(float* __restrict y, const float* x, long n) { for (long i = 0; i < n; ++i) y[i] += 2.0f * x[i]; }"
STENCIL = """void f(const float* __restrict u, const float* __restrict up, const float* __restrict down,
       float* __restrict out, long n) {
    for (long i = 1; i < n - 1; ++i) out[i] = 0.2f * (u[i - 1] + u[i] + u[i + 1] + up[i] + down[i]);
}"""
CHASE = "struct N { N* next; }; long f(N* p, long n) { for (long i = 0; i < n; ++i) p = p->next; return (long)p; }"
AOS = NEON + """void f(const float* in, float* __restrict out, long n) {
    for (long i = 0; i < n; i += 4) {
        float32x4x4_t p = vld4q_f32(in + 4 * i);
        for (int c = 0; c < 3; ++c) p.val[c] = vmulq_n_f32(p.val[c], 0.5f);
        vst4q_f32(out + 4 * i, p);
    }
}"""
SOA = NEON + """void f(const float* r, const float* g, const float* b, const float* a, float* __restrict R,
       float* __restrict G, float* __restrict B, float* __restrict A, long n) {
    for (long i = 0; i < n; i += 4) {
        vst1q_f32(R + i, vmulq_n_f32(vld1q_f32(r + i), 0.5f));
        vst1q_f32(G + i, vmulq_n_f32(vld1q_f32(g + i), 0.5f));
        vst1q_f32(B + i, vmulq_n_f32(vld1q_f32(b + i), 0.5f));
        vst1q_f32(A + i, vld1q_f32(a + i));
    }
}"""
SIX_STREAMS = """void f(float* __restrict o, const float* a, const float* b, const float* c, const float* d,
       const float* e, const float* g, long n) {
    for (long i = 0; i < n; ++i) o[i] = a[i] + b[i] + c[i] + d[i] + e[i] + g[i];
}"""
SDIV = "void f(const int* a, int d, int* __restrict o, long n) { for (long i = 0; i < n; ++i) o[i] = a[i] / d; }"
MULH = "void f(const int* a, int* __restrict o, long n) { for (long i = 0; i < n; ++i) o[i] = a[i] / 7; }"
ATOMIC = """void f(long* c, const long* x, long n) {
    for (long i = 0; i < n; ++i) __atomic_fetch_add(c, x[i], __ATOMIC_RELAXED);
}"""


def _tile(accumulators: int = 24) -> str:
    """An 8x12-style GEMM microkernel: more live vectors than ARM64EC's sixteen registers."""
    load = "".join(f"float32x4_t r{i} = vld1q_f32(c + {4 * i});" for i in range(accumulators))
    inputs = "".join(f"float32x4_t a{i} = vld1q_f32(a + {4 * i});" for i in range(6))
    inputs += "".join(f"float32x4_t b{i} = vld1q_f32(b + {4 * i});" for i in range(4))
    body = "".join(f"r{i} = vfmaq_f32(r{i}, a{i % 6}, b{i // 6});" for i in range(accumulators))
    store = "".join(f"vst1q_f32(c + {4 * i}, r{i});" for i in range(accumulators))
    return (NEON + "void f(const float* __restrict a, const float* __restrict b, float* c, long n) { "
            f"{load} for (long k = 0; k < n; ++k) {{ {inputs} a += 24; b += 16; {body} }} {store} }}")


TILE = _tile()


def _row(kernel, variant, view, profile=ORYON, **extra) -> dict:
    roof = view["roofline"] or {}
    budget = view["oryon"]["error_budget"] if "oryon" in view else None
    return {
        "kernel": kernel, "variant": variant, "profile": profile,
        "cycles_per_iter": view["cycles_per_iter"], "cycles_per_element": view["cycles_per_element"],
        "speedup": None, "bottleneck": view["bottleneck"], "regime": budget and budget["regime"],
        "floor": max(view["bounds"].values()) if budget else None,
        "error_pct": budget and budget["error_pct"],
        "badges": [h["code"] for h in view["hazards"] if h["severity"] == "warning"] if budget else [],
        "flops_per_byte": roof.get("flops_per_l1_byte"), "dram_gbs": roof.get("dram_gb_per_s"), **extra,
    }


def _oryon(kernel, variant, source, memory_detail=False, **options) -> dict:
    row = _row(kernel, variant, runner.simulate_kernel(source, ORYON, **options))
    if memory_detail:
        options.pop("work", None)
        result = engine.evaluate(source, **options)
        row["conflict_misses"] = (result["memory_per_iter"] or {}).get("conflict_misses")
        row["stack_accesses"] = sum(1 for i in result["loop"].instructions
                                    if (i.is_load or i.is_store) and "sp" in i.address_regs)
        row["abi_report"] = result["abi_report"]
    return row


def _against_first(rows: list) -> list:
    """Per-element speedup of each later variant over the first one."""
    base = rows[0]["cycles_per_element"]
    for row in rows[1:]:
        row["speedup"] = round(base / row["cycles_per_element"], 3)
    return rows


def _offset_by_line(source: str) -> dict:
    """{base register: 64 B x position}: arrays on 16 KB boundaries, nudged one line apart."""
    loop = engine.evaluate(source)["loop"]
    registers = sorted({i.address_regs[0] for i in loop.instructions if i.is_load or i.is_store})
    return {register: 64 * n for n, register in enumerate(registers)}


def oryon_rows() -> list:
    rows = _against_first([_oryon("1 dot", "scalar", SCALAR_DOT, working_set_bytes=L1),
                           _oryon("1 dot", "neon", DOT, working_set_bytes=L1)])
    rows.append(_oryon("2 reused fma", "32 KiB", REUSED_FMA, working_set_bytes=L1))
    rows.append(_oryon("3 streaming", "saxpy 4 MiB", SAXPY, working_set_bytes=L2))
    rows.append(_oryon("3 streaming", "dot 24 MiB", DOT, working_set_bytes=DRAM))
    rows.append(_oryon("3 streaming", "saxpy 24 MiB", SAXPY, working_set_bytes=DRAM))
    rows += _against_first([_oryon("4 gemm tile", abi, TILE, memory_detail=True, work=96, abi=abi)
                            for abi in ("classic_arm64", "arm64ec")])
    rows += [_oryon("5a stencil", label, STENCIL, working_set_bytes=size)
             for label, size in (("32 KiB", L1), ("4 MiB", L2), ("8 MiB", 8 << 20))]
    rows += [_oryon("5b chase 2M pages", f"{mib} MiB", CHASE, working_set_bytes=mib << 20, large_pages=True)
             for mib in (2, 6, 8)]
    rows += _against_first([_oryon("6 rgba", name, source, work=4, working_set_bytes=L1)
                            for name, source in (("aos ld4/st4", AOS), ("soa", SOA))])
    rows += _against_first([
        _oryon("7 16k stride", name, SIX_STREAMS, memory_detail=True, working_set_bytes=56 << 10, layout=layout)
        for name, layout in (("aligned_16k", "aligned_16k"), ("aligned + 64 B each", _offset_by_line(SIX_STREAMS)),
                             ("packed + 64 B pad", "staggered"))])
    rows += _against_first([_oryon("8 chase", name, CHASE, working_set_bytes=L2, large_pages=large)
                            for name, large in (("4 KiB pages", False), ("2 MiB pages", True))])
    rows += _against_first([_oryon("9 int divide", name, source, working_set_bytes=L1)
                            for name, source in (("sdiv", SDIV), ("multiply-high", MULH))])
    rows.append(_oryon("10 atomic add", "relaxed", ATOMIC, working_set_bytes=L1))
    return rows


def other_rows(profile: str) -> list:
    """The portable kernels on an Apple or x86 profile."""
    simulate = x86.simulate_kernel if profile.startswith(("amd", "intel")) else compare.simulate_kernel

    def row(kernel, variant, source, size):
        return _row(kernel, variant, simulate(source, profile, working_set_bytes=size), profile)

    rows = _against_first([row("1 dot", "scalar", SCALAR_DOT, L1), row("1 dot", "neon/simd", DOT, L1)])
    rows.append(row("2 reused fma", "32 KiB", REUSED_FMA, L1))
    rows.append(row("3 streaming", "saxpy 4 MiB", SAXPY, L2))
    rows.append(row("5a stencil", "4 MiB", STENCIL, L2))
    rows += _against_first([row("9 int divide", "sdiv", SDIV, L1), row("9 int divide", "multiply-high", MULH, L1)])
    return rows


def rows() -> list:
    return oryon_rows() + [row for profile in OTHERS for row in other_rows(profile)]


def below_floor(row: dict) -> bool:
    return bool(row["floor"]) and row["cycles_per_iter"] < BELOW_FLOOR * row["floor"]


def table(results: list) -> str:
    header = ("profile", "kernel", "variant", "cyc/iter", "floor", "cyc/elem", "speedup", "bottleneck", "error band",
              "badges")
    lines = [header]
    for r in results:
        per_element = r["cycles_per_element"]
        lines.append((
            r["profile"], r["kernel"], r["variant"], f"{r['cycles_per_iter']:.2f}",
            "-" if r["floor"] is None else f"{r['floor']:.2f}{' !' if below_floor(r) else ''}",
            "-" if per_element is None else f"{per_element:.3f}",
            "-" if r["speedup"] is None else f"{r['speedup']:.2f}x", r["bottleneck"],
            "-" if not r["error_pct"] else f"{r['error_pct'][0]}-{r['error_pct'][1]}%", ", ".join(r["badges"]) or "-"))
    widths = [max(len(line[n]) for line in lines) for n in range(len(header))]
    return "\n".join("  ".join(cell.ljust(width) for cell, width in zip(line, widths)).rstrip() for line in lines)


if __name__ == "__main__":
    print(table(rows()))
