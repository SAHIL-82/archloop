"""Roofline ridge points and the operating point of one simulated loop."""
from simulators.engine import analytical

FP32_FLOPS_PER_CYCLE = 32  # 4 pipes x 4 lanes x 2 (fused multiply-add)
L1_READ, L1_WRITE = 64, 32  # bytes per cycle
LATENCY_BOUND = 1.5  # simulated time this far above every throughput bound means latency decides


def ridges(profile: dict) -> dict:
    """FLOPs per byte at which compute and bandwidth meet, at the profile's clock."""
    gflops = FP32_FLOPS_PER_CYCLE * profile["clock"]["peak_ghz"]
    dram = profile["oryon_ext"]["dram"]
    cap = profile["oryon_ext"]["memory"]["single_core_dram_gbs"]
    return {"l1d_fp32": FP32_FLOPS_PER_CYCLE / L1_READ,
            "dram_fp32_peak": round(gflops / dram["peak_gbs"], 2),
            "dram_fp32_sustained": round(gflops / dram["sustained_gbs"], 2),
            "dram_fp32_single_core_cap": round(gflops / cap, 2)}


def point(instructions: list, uops: list, stats, cycles: float, profile: dict) -> dict:
    """Throughput bounds per iteration, the binding one, and the shared roofline fields."""
    flops = analytical.flops_per_iteration(instructions)
    read, write = sum(u.read_bytes for u in uops), sum(u.write_bytes for u in uops)
    bounds = {"compute": flops / FP32_FLOPS_PER_CYCLE, "load_ports": read / L1_READ,
              "store_ports": write / L1_WRITE}
    dram_bytes = 0.0
    if stats:
        h = profile["memory"]["hierarchy"]
        dram_rate = h["dram_efficiency"] * profile["memory"]["dram_bandwidth_gbs"] / profile["clock"]["peak_ghz"]
        dram_bytes = stats.per_iteration("dram_bytes")
        bounds.update(l2_bandwidth=stats.per_iteration("l2_bytes") / h["l2_bytes_per_cycle"],
                      slc_bandwidth=stats.per_iteration("slc_bytes") / h["slc_bytes_per_cycle"],
                      dram_bandwidth=dram_bytes / dram_rate)
    binding = max(bounds, key=bounds.get)
    level = None
    if cycles > LATENCY_BOUND * bounds[binding]:
        binding = "latency"
        misses = {k: v for k, v in stats.traffic.demand_by_level.items() if v} if stats else {}
        level = max(misses, key=misses.get) if misses else None
    result = analytical.roofline(cycles, binding, flops, dram_bytes, profile, level)
    result.update(binding=binding, bounds={k: round(v, 4) for k, v in bounds.items()},
                  flops_per_l1_byte=round(flops / (read + write), 4) if read + write else None,
                  ridges=ridges(profile))
    return result
