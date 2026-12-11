"""Memory address traces for the hierarchy model.

symbolic_trace(): infers addresses from a parsed loop. Runs nothing.
native_trace():   compiles the kernel with load/store instrumentation and RUNS it on
                  this machine. Opt-in only; screen untrusted source first.
"""
import os
import platform
import random
import re
import struct
import subprocess
import tempfile
from pathlib import Path

from ..frontend import compiler_driver
from . import model

LINE = 64
MAX_PERIOD = 2_000_000


class TraceUnknown(ValueError):
    """The addresses cannot be established without guessing."""


class AddressUnderivable(TraceUnknown):
    """An address stride cannot be derived, although no loaded value feeds the address.

    The loop can still be timed with every access in L1; callers fall back to that and say so.
    """


class NativeUnavailable(RuntimeError):
    pass


class AddressTrace:
    """sites: [(uop index, access bytes, is_store)]; period: iterations before the pattern repeats.
    line_step: iterations that stay within the same cache lines, which a replay may skip.
    """

    def __init__(self, sites, period, address, line_step=1):
        self.sites, self.period, self.address, self.line_step = sites, period, address, line_step


def list_trace(uops, addresses: dict) -> AddressTrace:
    """Explicit addresses: {uop index: [address of iteration 0, 1, ...]} (each list repeats)."""
    sites = [(u.index, u.read_bytes + u.write_bytes, u.is_store) for u in uops if u.index in addresses]
    period = max(len(a) for a in addresses.values())
    return AddressTrace(sites, period, lambda index, k: addresses[index][k % len(addresses[index])])


# ---- symbolic synthesis -------------------------------------------------------
# A value is {register at loop entry: coefficient, None: constant}, or LOADED / UNKNOWN.

LOADED, UNKNOWN = "loaded", "unknown"


def _combine(a, b, scale=1):
    for v in (LOADED, UNKNOWN):
        if v in (a, b):
            return v
    out = dict(a)
    for key, coefficient in b.items():
        out[key] = out.get(key, 0) + scale * coefficient
    return {k: c for k, c in out.items() if c or k is None}


def _number(text):
    return int(text.strip().lstrip("#"), 0)


class _Registers(dict):
    def __missing__(self, reg):
        return {reg: 1, None: 0}


def _operand(registers, operands, k):
    """Value of operand k, applying a following shift or extend."""
    text = operands[k].strip()
    if text.startswith("#"):
        value = {None: _number(text)}
    else:
        name = text.lower()
        if name in ("xzr", "wzr"):
            return {None: 0}
        value = registers["x" + name[1:] if re.fullmatch(r"w\d+", name) else name]
    if k + 1 < len(operands):
        shift = re.fullmatch(r"(lsl|[su]xt[wx])(?:\s+#(\d+))?", operands[k + 1].strip().lower())
        if shift:
            value = _combine({None: 0}, value, 1 << int(shift.group(2) or 0))
    return value


def _execute(instruction, registers):
    """Update integer registers; return the address expression for a memory instruction."""
    m, ops = instruction.mnemonic, instruction.operands
    mem_at = next((k for k, o in enumerate(ops) if o.startswith("[")), None)
    if mem_at is not None:
        parts = [p.strip() for p in ops[mem_at].strip("[]!").split(",")]
        base = _operand(registers, parts, 0) if len(parts) == 1 else registers[parts[0].lower()]
        address = base
        if len(parts) > 1:
            address = _combine(base, _operand(registers, parts, 1))
        if instruction.is_load:
            for reg in instruction.dst_regs:
                registers[reg] = LOADED
        if instruction.writeback_reg:
            if ops[mem_at].endswith("!"):
                registers[instruction.writeback_reg] = address
            else:
                registers[instruction.writeback_reg] = _combine(base, _operand(registers, ops, mem_at + 1))
        return address

    targets = [r for r in instruction.dst_regs if r.startswith("x") or r == "sp"]
    if not targets:
        return None
    value = UNKNOWN
    if m in ("add", "adds", "sub", "subs") and len(ops) >= 3:
        value = _combine(_operand(registers, ops, 1), _operand(registers, ops, 2), -1 if m.startswith("sub") else 1)
    elif m in ("mov", "movz") and len(ops) == 2:
        value = _operand(registers, ops, 1)
    elif m == "lsl" and len(ops) == 3 and ops[2].startswith("#"):
        value = _combine({None: 0}, _operand(registers, ops, 1), 1 << _number(ops[2]))
    elif any(registers[r] == LOADED for r in instruction.src_regs if r.startswith("x")):
        value = LOADED
    for reg in targets:
        registers[reg] = value
    return None


def symbolic_trace(loop, profile: dict, working_set_bytes: int, seed: int = 0, place=None) -> AddressTrace:
    """Each base pointer gets its own array of working_set_bytes / arrays, walked cyclically.

    place(number, base registers, array bytes) -> base address, for models where array placement matters.
    """
    # A nested loop is traced as its innermost loop alone: addresses that move with an outer
    # counter are loop-invariant here, and the callers disclose that.
    instructions = getattr(loop, "instructions", loop)
    uops = model.build_uops(instructions, profile)

    registers, expressions = _Registers(), {}
    for uop in uops:
        if not uop.slots:  # writeback is applied with its load/store
            continue
        for instruction in uop.instructions:
            address = _execute(instruction, registers)
            if address is not None and (uop.is_load or uop.is_store):
                expressions[uop.index] = address
    if not expressions:
        raise TraceUnknown("the loop makes no memory accesses")

    def stride_of(reg):
        end = registers[reg]
        if end == LOADED:
            return LOADED
        if end != UNKNOWN and set(end) <= {reg, None} and end.get(reg) == 1:
            return end[None]
        return UNKNOWN

    plan = {}  # uop index -> (array key, offset, stride) ; stride None = irregular
    for index, expression in expressions.items():
        if expression == UNKNOWN:
            raise AddressUnderivable(f"address cannot be derived: {uops[index].text}")
        if expression == LOADED:
            plan[index] = (("irregular",), 0, None)
            continue
        symbols = tuple(sorted(k for k in expression if k is not None))
        strides = {s: stride_of(s) for s in symbols}
        if UNKNOWN in strides.values():
            raise AddressUnderivable(f"induction stride cannot be derived: {uops[index].text}")
        if LOADED in strides.values():
            fixed = tuple(s for s in symbols if strides[s] != LOADED)
            plan[index] = (("irregular", *fixed), 0, None)
        else:
            plan[index] = (symbols, expression.get(None, 0), sum(expression[s] * strides[s] for s in symbols))

    arrays = sorted({key for key, _, _ in plan.values()})
    size = working_set_bytes // len(arrays) // 128 * 128
    if size < 128:
        raise TraceUnknown("working set too small for this loop")
    page = profile["memory"]["page_size_kb"] * 1024
    bases = {key: place(number, key, size) if place else (number + 1) * ((size // page + 2) * page)
             for number, key in enumerate(arrays)}

    periods = [max(1, size // abs(stride)) for _, _, stride in plan.values() if stride]
    irregular = any(stride is None for _, _, stride in plan.values())
    period = max(periods + ([size // LINE] if irregular else []) + [1])
    fastest = max((abs(stride) for _, _, stride in plan.values() if stride), default=0)
    line_step = LINE // fastest if fastest and fastest <= LINE and not irregular else 1
    if period // line_step > MAX_PERIOD:
        raise TraceUnknown(f"working set needs {period} iterations per pass (limit {MAX_PERIOD})")

    order = list(range(size // LINE))
    random.Random(seed).shuffle(order)

    def address(index, iteration):
        key, offset, stride = plan[index]
        if stride is None:
            return bases[key] + order[(iteration + 7919 * index) % len(order)] * LINE
        if stride:
            iteration %= max(1, size // abs(stride))
        return bases[key] + (offset + stride * iteration) % size

    sites = [(u.index, u.read_bytes + u.write_bytes, u.is_store) for u in uops if u.index in plan]
    return AddressTrace(sites, period, address, line_step)


# ---- native instrumented run --------------------------------------------------

RECORD = struct.Struct("<QIHH")  # address, site, bytes, is_store
MAX_RECORDS = 12_000_000

_HARNESS = r"""
#include <cstdint>
#include <cstdio>
#include <cstdlib>
void archloop_run();
namespace {
struct Record { std::uint64_t address; std::uint32_t site; std::uint16_t bytes, store; };
Record* records; std::size_t used; bool active;
std::uint64_t moved[2];
// Lines recorded recently. A hit within the last WINDOW records is certainly still in L1.
struct Seen { std::uint64_t key; std::size_t at; } seen[1024];
constexpr std::size_t WINDOW = 64;
inline void note(const void* p, unsigned bytes, unsigned store, void* pc) {
    if (!active) return;
    moved[store] += bytes;
    const auto address = reinterpret_cast<std::uintptr_t>(p);
    const auto site = reinterpret_cast<std::uintptr_t>(pc);
    const std::uint64_t key = ((address >> 6) << 1) | store;
    Seen& s = seen[(key ^ (key >> 10) ^ (key >> 20)) & 1023];
    if (s.key == key && used - s.at < WINDOW) return;
    s = {key, used};
    if (used == MAX_RECORDS) { std::fputs("trace overflow\n", stderr); std::_Exit(3); }
    records[used++] = {address, static_cast<std::uint32_t>(site), static_cast<std::uint16_t>(bytes),
                       static_cast<std::uint16_t>(store)};
}
}
#define HOOK(name, bytes, store) \
    extern "C" void name(void* p) { note(p, bytes, store, __builtin_return_address(0)); }
HOOK(__sanitizer_cov_load1, 1, 0) HOOK(__sanitizer_cov_load2, 2, 0) HOOK(__sanitizer_cov_load4, 4, 0)
HOOK(__sanitizer_cov_load8, 8, 0) HOOK(__sanitizer_cov_load16, 16, 0)
HOOK(__sanitizer_cov_store1, 1, 1) HOOK(__sanitizer_cov_store2, 2, 1) HOOK(__sanitizer_cov_store4, 4, 1)
HOOK(__sanitizer_cov_store8, 8, 1) HOOK(__sanitizer_cov_store16, 16, 1)

int main(int, char** argv) {
    records = static_cast<Record*>(std::malloc(MAX_RECORDS * sizeof(Record)));
    if (!records) return 2;
    active = true;
    archloop_run();                       // warm-up call
    const std::uint64_t warm = used;
    moved[0] = moved[1] = 0;
    for (auto& s : seen) s = {};
    archloop_run();                       // measured call
    active = false;
    std::FILE* f = std::fopen(argv[1], "wb");
    if (!f) return 2;
    const std::uint64_t head[4] = {warm, used - warm, moved[0], moved[1]};
    std::fwrite(head, sizeof head, 1, f);
    std::fwrite(records, sizeof(Record), used, f);
    return std::fclose(f) ? 2 : 0;
}
"""


class NativeTrace:
    def __init__(self, warm: bytes, measured: bytes, load_bytes: int, store_bytes: int):
        self.warm, self.measured = warm, measured
        self.load_bytes, self.store_bytes = load_bytes, store_bytes  # of the measured call, before merging

    def replay(self, cache):
        """Warm `cache` with the first call and return the traffic of the second."""
        for records in (self.warm, self.measured):
            cache.reset_counts()
            access = cache.access
            for address, site, size, store in RECORD.iter_unpack(records):
                access(site, address, size, bool(store))
        return cache.traffic


def _sandbox(workdir: str) -> str:
    return ('(version 1)(allow default)(deny network*)(deny process-fork)'
            f'(deny file-read* (subpath "/Users"))(allow file-read* (subpath "{workdir}"))'
            f'(deny file-write*)(allow file-write* (subpath "{workdir}"))')


def native_trace(kernel_source: str, driver_source: str, profile: dict, timeout: float = 60) -> NativeTrace:
    """`driver_source` declares the kernel and defines `void archloop_run()`. Only the kernel is instrumented."""
    if platform.system() != "Darwin" or platform.machine() != "arm64" or profile["isa"]["arch"] != "aarch64":
        raise NativeUnavailable("native tracing needs an arm64 macOS host and an AArch64 profile")
    clang = compiler_driver.find_clang()
    if not clang or not os.access("/usr/bin/sandbox-exec", os.X_OK):
        raise NativeUnavailable("native tracing needs clang++ and sandbox-exec")

    flags = ["-std=c++17", "-O3", "-ffast-math", f"-mcpu={profile['isa']['mcpu']}"]
    with tempfile.TemporaryDirectory(prefix="archloop-trace-") as tmp:
        work = Path(os.path.realpath(tmp))
        (work / "kernel.cpp").write_text(kernel_source)
        (work / "driver.cpp").write_text(driver_source)
        (work / "harness.cpp").write_text(_HARNESS)
        steps = [
            [clang, *flags, "-fsanitize-coverage=edge,trace-loads,trace-stores", "-c", "kernel.cpp"],
            [clang, *flags, "-c", "driver.cpp"],
            [clang, *flags, f"-DMAX_RECORDS={MAX_RECORDS}", "-c", "harness.cpp"],
            [clang, "kernel.o", "driver.o", "harness.o", "-o", "trace"],
            ["/usr/bin/sandbox-exec", "-p", _sandbox(str(work)), str(work / "trace"), str(work / "trace.bin")],
        ]
        for step in steps:
            try:
                proc = subprocess.run(step, cwd=work, capture_output=True, text=True, timeout=timeout,
                                      env={"PATH": "/usr/bin:/bin", "TMPDIR": str(work)})
            except subprocess.TimeoutExpired as exc:
                raise compiler_driver.CompileError(f"native trace timed out after {timeout}s") from exc
            if proc.returncode:
                raise compiler_driver.CompileError(
                    f"native trace failed ({proc.returncode}): {proc.stderr.strip()[-2000:]}")
        data = (work / "trace.bin").read_bytes()
    warm, measured, loaded, stored = struct.unpack_from("<4Q", data)
    start = 32
    middle = start + warm * RECORD.size
    return NativeTrace(data[start:middle], data[middle:middle + measured * RECORD.size], loaded, stored)


# ---- static source check ------------------------------------------------------

WARNING = "128B_COHERENCE_GRANULE_WARNING"
_SHARED = re.compile(r"\batomic\b|\bvolatile\b|\bthread|\bmutex\b|per_?thread", re.I)
_SIXTY_FOUR = re.compile(r"alignas\s*\(\s*64\s*\)|__aligned__\s*\(\s*64\s*\)|"
                         r"\bchar\s+\w*pad\w*\s*\[\s*64\b", re.I)


def coherence_warnings(source: str) -> list:
    """Heuristic text scan for 64-byte separation of data shared between threads."""
    code = re.sub(r"//[^\n]*|/\*.*?\*/", lambda m: "\n" * m.group().count("\n"), source, flags=re.S)
    blocks = []  # (start, end) of struct/class bodies
    for match in re.finditer(r"\b(?:struct|class)\b[^;{]*\{", code):
        depth, position = 1, match.end()
        while position < len(code) and depth:
            depth += {"{": 1, "}": -1}.get(code[position], 0)
            position += 1
        blocks.append((match.start(), position))

    warnings = []
    for match in _SIXTY_FOUR.finditer(code):
        inside = [(a, b) for a, b in blocks if a <= match.start() < b]
        if inside:
            a, b = min(inside, key=lambda s: s[1] - s[0])
            context = code[a:b]
        else:
            start = max(code.rfind(";", 0, match.start()), code.rfind("}", 0, match.start())) + 1
            end = code.find(";", match.end())
            context = code[start:end if end >= 0 else len(code)]
        if _SHARED.search(context):
            line = code.count("\n", 0, match.start()) + 1
            warnings.append(f"{WARNING}: line {line}: `{match.group().strip()}` separates shared data by 64 bytes, "
                            "but L2/SLC coherence works on 128-byte lines")
    return warnings
