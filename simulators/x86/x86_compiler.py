"""Cross-compile a C++ kernel snippet to x86-64 assembly on any host (compile only, never run).

Working flags, verified with Apple clang 21 and Homebrew LLVM 23.1.7 on Apple Silicon:

    clang++ --target=x86_64-unknown-linux-gnu -std=c++17 -O3 -ffast-math -S \\
            -ffreestanding -nostdinc++ -march={skylake,raptorlake,znver4,znver5}
    llvm-mca -mtriple=x86_64-unknown-linux-gnu -mcpu=<same as -march>

No x86 sysroot is installed or needed, so kernels must be freestanding: `#include <cstddef>` and
other library headers fail. Use `long` / `__SIZE_TYPE__`; compiler headers such as <immintrin.h>
and <stdint.h> are not guaranteed either.

At -march=znver4/znver5 clang vectorizes with ZMM by default (YMM in the epilogue); pass
vector_width=256 (-mprefer-vector-width=256) for YMM-only code.
-march=raptorlake has no AVX-512, matching consumer parts.

The source is handed to the local compiler, so sandbox it before exposing this to untrusted callers.
"""
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from simulators.frontend.compiler_driver import (CompileError, CompileResult, ForbiddenFlagError,
                                                 find_llvm_mca)

TRIPLE = "x86_64-unknown-linux-gnu"
# There is no x86 sysroot here. These shims supply the part of <cstddef>, <cmath>, <vector> and the
# other allowed headers that numeric kernels use; anything missing fails to compile.
INCLUDE_DIR = Path(__file__).resolve().parent / "freestanding_inc"
BASE_FLAGS = ["-std=c++17", "-O3", "-ffast-math", "-S", f"--target={TRIPLE}",
              "-ffreestanding", "-nostdinc++", "-isystem", str(INCLUDE_DIR)]
# Homebrew first so clang and llvm-mca come from the same LLVM release.
CLANG_CANDIDATES = ("/opt/homebrew/opt/llvm/bin/clang++", "/usr/local/opt/llvm/bin/clang++")


def find_clang():
    return (os.environ.get("CLANGXX")
            or next((c for c in CLANG_CANDIDATES if os.access(c, os.X_OK)), None)
            or shutil.which("clang++"))


def check_flags(flags, profile: dict) -> None:
    forbidden = set(profile["isa"]["forbidden_flags"])
    for flag in flags:
        if flag in forbidden:
            raise ForbiddenFlagError(f"{flag} is forbidden for {profile['id']}")
        if flag.startswith(("-march=", "-mcpu=", "--target", "-target")):
            raise ForbiddenFlagError(f"{flag}: the target CPU comes from the profile")


def compile_kernel(source: str, profile: dict, extra_flags=(), vector_width: int = None,
                   timeout: float = 60, syntax: str = "att") -> CompileResult:
    """syntax="intel" emits Intel-syntax assembly, which asm_parser requires."""
    extra_flags = list(extra_flags)
    check_flags(extra_flags, profile)
    if vector_width is not None:
        if vector_width > profile["isa"]["simd_bits"]:
            raise ForbiddenFlagError(f"{profile['id']} has no {vector_width}-bit SIMD")
        extra_flags.append(f"-mprefer-vector-width={vector_width}")
    if syntax not in ("att", "intel"):
        raise ValueError(f"unknown syntax {syntax!r}")
    if syntax == "intel":
        extra_flags.append("-masm=intel")
    clang = find_clang()
    if not clang:
        raise CompileError("clang++ not found (set CLANGXX)")

    march = profile["isa"]["mcpu"]
    with tempfile.TemporaryDirectory(prefix="archloop-x86-") as tmp:
        src = Path(tmp) / "kernel.cpp"
        src.write_text(source)
        cmd = [clang, *BASE_FLAGS, f"-march={march}", *extra_flags, "-o", "-", str(src)]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=tmp)
        except subprocess.TimeoutExpired as exc:
            raise CompileError(f"clang++ timed out after {timeout}s") from exc
    if proc.returncode != 0:
        raise CompileError(proc.stderr.strip())
    return CompileResult(asm=proc.stdout, cmd=cmd, mcpu=march, stderr=proc.stderr)


def mca(asm: str, profile: dict, timeout: float = 60) -> str:
    """Run llvm-mca over whole assembly text. A smoke check that it parses, not a loop prediction."""
    tool = find_llvm_mca()
    if not tool:
        raise CompileError("llvm-mca not found")
    cmd = [tool, f"-mtriple={TRIPLE}", f"-mcpu={profile['isa']['mcpu']}"]
    proc = subprocess.run(cmd, input=asm, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise CompileError(proc.stderr.strip())
    return proc.stdout


_DISASSEMBLY = re.compile(r"^\s*([0-9a-f]+):\s+((?:[0-9a-f]{2} )+)\s*(.*)$")


def find_llvm_tool(name: str):
    mca_path = find_llvm_mca()
    if mca_path and os.access(Path(mca_path).with_name(name), os.X_OK):
        return str(Path(mca_path).with_name(name))
    return shutil.which(name)


def assemble(source: str, timeout: float = 60) -> list:
    """Assemble Intel-syntax text and return [(offset, encoding bytes, disassembly)] in order."""
    assembler, objdump = find_llvm_tool("llvm-mc"), find_llvm_tool("llvm-objdump")
    if not assembler or not objdump:
        raise CompileError("llvm-mc and llvm-objdump are needed for instruction encodings")
    with tempfile.TemporaryDirectory(prefix="archloop-x86-") as tmp:
        src, obj = Path(tmp) / "block.s", Path(tmp) / "block.o"
        src.write_text(".intel_syntax noprefix\n" + source)
        for cmd in ([assembler, f"-triple={TRIPLE}", "-filetype=obj", str(src), "-o", str(obj)],
                    [objdump, "-d", "--x86-asm-syntax=intel", str(obj)]):
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=tmp)
            if proc.returncode != 0:
                raise CompileError(proc.stderr.strip())
    rows, prefix = [], None
    for m in map(_DISASSEMBLY.match, proc.stdout.splitlines()):
        if not m:
            continue
        offset, encoding, text = int(m.group(1), 16), bytes.fromhex(m.group(2)), m.group(3)
        if prefix:  # llvm-objdump prints `lock` on its own line: it is part of the next instruction
            offset, encoding, text = prefix[0], prefix[1] + encoding, f"{prefix[2]} {text}"
        prefix = (offset, encoding, text) if text.strip() == "lock" else None
        if not prefix:
            rows.append((offset, encoding, text))
    return rows
