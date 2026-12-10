"""Roofline and Little's-law bounds for the x86 targets.

DRAM ceiling: the profile's peak bandwidth times its efficiency factor, unless the caller gives
`dram_gbs`. Streams the prefetcher predicts run at that ceiling. Misses it cannot predict are
limited by how many can be outstanding: BW = misses * 64 bytes / latency.
"""
import re

from simulators.engine import analytical

LINE = 64

_FMA = re.compile(r"^vf(n)?m(add|sub|addsub|subadd)(132|213|231)([sp])([sd])$")
_ONE = re.compile(r"^v?(add|sub|mul|div|sqrt|max|min)([sp])([sd])$")


def flops_per_iteration(instructions) -> int:
    total = 0
    for instruction in instructions:
        name = instruction.mnemonic
        match, per_lane = _FMA.match(name), 2
        if not match:
            match, per_lane = _ONE.match(name), 1
        if not match:
            continue
        packed, element = match.groups()[-2:]
        lanes = instruction.operands[0].width // (32 if element == "s" else 64) if packed == "p" else 1
        total += per_lane * lanes
    return total


def dram_ceiling_gbs(profile: dict, dram_gbs: float = None) -> float:
    if dram_gbs is not None:
        if dram_gbs <= 0:
            raise ValueError("dram_gbs must be positive")
        return float(dram_gbs)
    memory = profile["memory"]
    return round(memory["dram_bandwidth_gbs"] * memory["hierarchy"]["dram_efficiency"], 2)


def littles_law(profile: dict, dram_gbs: float = None) -> dict:
    """Single-core bandwidth for demand misses to DRAM (bytes per ns is GB/s)."""
    ext = profile["x86_ext"]
    latency = profile["memory"]["hierarchy"]["dram_latency_ns"]
    ceiling = dram_ceiling_gbs(profile, dram_gbs)
    out = {"outstanding_l1_misses": ext["l1d_miss_slots"], "latency_ns": latency,
           "uncapped_gbs": round(ext["l1d_miss_slots"] * LINE / latency, 2)}
    out["gbs"] = min(out["uncapped_gbs"], ceiling)
    if "l2_miss_queue" in ext:
        out["outstanding_l2_misses"] = ext["l2_miss_queue"]
        out["l2_queue_gbs"] = min(round(ext["l2_miss_queue"] * LINE / latency, 2), ceiling)
    return out


def peak_gflops(profile: dict) -> float:
    """Double-precision FMA peak at the profile's boost clock."""
    fma = profile["x86_ext"]["fma"]
    lanes = fma["units_512"] * 8 if fma["zmm_mode"] == "native" else fma["units_256"] * 4
    return round(2 * lanes * profile["clock"]["peak_ghz"], 2)


def bandwidths_gbs(profile: dict, dram_gbs: float = None) -> dict:
    ghz = profile["clock"]["peak_ghz"]
    path = profile["x86_ext"]["vector_mem_per_cycle"]
    hierarchy = profile["memory"]["hierarchy"]
    return {"L1D": round(path["loads"] * path["width_bits"] / 8 * ghz, 2),
            "L2": round(hierarchy["l2_bytes_per_cycle"] * ghz, 2),
            "L3": round(hierarchy["slc_bytes_per_cycle"] * ghz, 2),
            "DRAM": dram_ceiling_gbs(profile, dram_gbs)}


def build(cycles: float, binding: str, flops: int, accessed_bytes: float, dram_bytes: float, profile: dict,
          dram_gbs: float = None, served_by: str = None) -> dict:
    """The M-series roofline point (same first four keys) with the x86 ceilings around it."""
    level = None
    if binding == "memory_latency":
        level = {"L3": "SLC"}.get(served_by, served_by)
    point = analytical.roofline(cycles, binding, flops, dram_bytes, profile, level)
    if binding in ("store_forwarding", "lsu_4k_alias"):
        point["regime"] = "LSU_HAZARD_BOUND"
    peak = peak_gflops(profile)
    intensity = flops / accessed_bytes if accessed_bytes else None
    ceilings = {name: {"gb_per_s": rate,
                       "gflops": None if intensity is None else round(min(peak, intensity * rate), 2),
                       "ridge_flop_per_byte": round(peak / rate, 3)}
                for name, rate in bandwidths_gbs(profile, dram_gbs).items()}
    point.update(binding=binding, clock_ghz=profile["clock"]["peak_ghz"], peak_gflops=peak,
                 kernel_arithmetic_intensity=None if intensity is None else round(intensity, 4),
                 ceilings=ceilings, ridge_point=ceilings["DRAM"]["ridge_flop_per_byte"],
                 dram_ceiling_gbs=ceilings["DRAM"]["gb_per_s"], littles_law=littles_law(profile, dram_gbs))
    return point
