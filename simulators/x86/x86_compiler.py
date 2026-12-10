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
import shutil
import subprocess
import tempfile
from pathlib import Path

from simulators.frontend.compiler_driver import (CompileError, CompileResult, ForbiddenFlagError,
                                                 find_llvm_mca)

TRIPLE = "x86_64-unknown-linux-gnu"
BASE_FLAGS = ["-std=c++17", "-O3", "-ffast-math", "-S", f"--target={TRIPLE}",
              "-ffreestanding", "-nostdinc++"]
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
                   timeout: float = 60) -> CompileResult:
    extra_flags = list(extra_flags)
    check_flags(extra_flags, profile)
    if vector_width is not None:
        if vector_width > profile["isa"]["simd_bits"]:
            raise ForbiddenFlagError(f"{profile['id']} has no {vector_width}-bit SIMD")
        extra_flags.append(f"-mprefer-vector-width={vector_width}")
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
