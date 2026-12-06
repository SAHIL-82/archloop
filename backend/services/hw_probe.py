"""Host hardware probe: OS, arch, cores, cache-line size, SIMD ISA."""
import os
import platform
import subprocess


def _sysctl(name: str):
    try:
        return subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, timeout=5).stdout.strip() or None
    except Exception:
        return None


def _norm_arch(m: str) -> str:
    m = m.lower()
    if m in ("arm64", "aarch64"):
        return "arm64"
    if m in ("x86_64", "amd64"):
        return "x86_64"
    return m


def _cache_line(os_name: str, arch: str) -> int:
    if os_name == "Darwin":
        v = _sysctl("hw.cachelinesize")
        if v and v.isdigit():
            return int(v)
    elif os_name == "Linux":
        try:
            with open("/sys/devices/system/cpu/cpu0/cache/index0/coherency_line_size") as f:
                return int(f.read().strip())
        except Exception:
            pass
    return 128 if (os_name == "Darwin" and arch == "arm64") else 64


def _simd(os_name: str, arch: str) -> str:
    if arch == "arm64":
        return "NEON 128-bit"
    flags = ""
    if os_name == "Darwin":
        flags = ((_sysctl("machdep.cpu.features") or "") + " " + (_sysctl("machdep.cpu.leaf7_features") or "")).lower()
    elif os_name == "Linux":
        try:
            with open("/proc/cpuinfo") as f:
                flags = next((l for l in f if l.startswith("flags")), "").lower()
        except Exception:
            pass
    if "avx512f" in flags:
        return "AVX-512 512-bit"
    if "avx2" in flags:
        return "AVX2 256-bit"
    if "avx" in flags:
        return "AVX 256-bit"
    return "SSE2 128-bit"


def probe() -> dict:
    os_name = platform.system()
    arch = _norm_arch(platform.machine())
    logical = os.cpu_count() or 1
    physical = None
    if os_name == "Darwin":
        v = _sysctl("hw.physicalcpu")
        physical = int(v) if v and v.isdigit() else None
    physical = physical or logical
    return {
        "os": os_name,
        "arch": arch,
        "logical_cores": logical,
        "physical_cores": physical,
        "cache_line_bytes": _cache_line(os_name, arch),
        "simd": _simd(os_name, arch),
    }
