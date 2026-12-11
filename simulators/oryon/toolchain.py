"""Extra compiler flags for Oryon. There is no AArch64 Linux sysroot here, so it uses the x86 header shims."""
from pathlib import Path

_SHIMS = Path(__file__).resolve().parents[1] / "x86" / "freestanding_inc"
CROSS_FLAGS = ["-ffreestanding", "-nostdinc++", "-isystem", str(_SHIMS)]


def cross_flags(profile: dict) -> list:
    return CROSS_FLAGS if profile["family"] == "snapdragon" else []
