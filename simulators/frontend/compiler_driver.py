"""Compile a C++ kernel snippet to AArch64 assembly for a given CPU profile.

Only compiles (-S); the snippet is never executed. The source is still handed to
the local compiler, so sandbox it before exposing this to untrusted callers.
"""
import logging
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from simulators.oryon.toolchain import cross_flags

log = logging.getLogger(__name__)

BASE_FLAGS = ["-std=c++17", "-O3", "-ffast-math", "-S"]

# CPUs that upstream LLVM schedules with the A7 CycloneModel.
CYCLONE_MODEL_CPUS = frozenset(
    ["cyclone", "apple-latest"]
    + [f"apple-a{n}" for n in range(7, 18)]
    + [f"apple-m{n}" for n in range(1, 5)]
)

MCA_CANDIDATES = ("/opt/homebrew/opt/llvm/bin/llvm-mca", "/usr/local/opt/llvm/bin/llvm-mca")


class CompileError(RuntimeError):
    pass


class ForbiddenFlagError(ValueError):
    pass


@dataclass
class CompileResult:
    asm: str
    cmd: list
    mcpu: str
    warnings: list = field(default_factory=list)
    stderr: str = ""  # diagnostics, including any -Rpass remarks


def find_clang():
    return os.environ.get("CLANGXX") or shutil.which("clang++")


def find_llvm_mca():
    found = shutil.which("llvm-mca")
    return found or next((c for c in MCA_CANDIDATES if os.access(c, os.X_OK)), None)


def mcpu_for(profile: dict) -> str:
    return profile["isa"]["mcpu"]


def check_llvm_mca_model(mcpu: str):
    """Warn if stock llvm-mca would model `mcpu` with CycloneModel. Returns the warning or None."""
    if mcpu not in CYCLONE_MODEL_CPUS:
        return None
    message = (
        f"upstream LLVM schedules {mcpu} with the 2013 A7 CycloneModel (6-wide, 2 loads, 8c FMLA); "
        "stock llvm-mca numbers are not representative of this core"
    )
    log.warning(message)
    return message


def check_flags(flags, profile: dict) -> None:
    forbidden = set(profile["isa"]["forbidden_flags"])
    apple = profile["family"] == "apple_silicon"
    for flag in flags:
        if flag in forbidden:
            raise ForbiddenFlagError(f"{flag} is forbidden for {profile['id']}")
        if apple and (flag.startswith("-march=armv9") or "+sve" in flag):
            raise ForbiddenFlagError(f"{flag} would emit SVE, which Apple P-cores cannot run outside streaming mode")
        if profile["family"] == "snapdragon" and (
                flag.startswith("-march=armv9") or any(f in flag for f in ("+sve", "+sme", "+memtag"))):
            raise ForbiddenFlagError(f"{flag}: Oryon has no SVE, SME or MTE")
        if flag.startswith("-mcpu="):
            raise ForbiddenFlagError(f"{flag}: the target CPU comes from the profile")


def compile_kernel(source: str, profile: dict, extra_flags=(), timeout: float = 60) -> CompileResult:
    extra_flags = list(extra_flags)
    check_flags(extra_flags, profile)
    clang = find_clang()
    if not clang:
        raise CompileError("clang++ not found (set CLANGXX)")

    mcpu = mcpu_for(profile)
    warnings = [w for w in [check_llvm_mca_model(mcpu)] if w]
    with tempfile.TemporaryDirectory(prefix="archloop-sim-") as tmp:
        src = Path(tmp) / "kernel.cpp"
        src.write_text(source)
        triple = profile["isa"]["target_triple"]
        features = "".join(f"+{f}" for f in profile["isa"].get("mcpu_features", ()))
        cmd = [clang, *BASE_FLAGS, f"-mcpu={mcpu}{features}", "-target", triple,
               *cross_flags(profile), *extra_flags, "-o", "-", str(src)]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=tmp)
        except subprocess.TimeoutExpired as exc:
            raise CompileError(f"clang++ timed out after {timeout}s") from exc
    if proc.returncode != 0:
        raise CompileError(proc.stderr.strip())
    return CompileResult(asm=proc.stdout, cmd=cmd, mcpu=mcpu, warnings=warnings, stderr=proc.stderr)
