"""One Oryon kernel, end to end: C++ (or assembly) to a core and memory study.

`oryon.runner` builds the public `simulate_kernel` and `compare` results on this. Not validated against
hardware. Runs nothing.
"""
from simulators.engine import compare, model, trace_gen
from simulators.engine.memory import MemoryStats
from simulators.frontend import aarch64_parser, compiler_driver
from simulators.oryon import decode, memory, regimes, reu, roofline, traces
from simulators.oryon.backend import OryonBackEnd
from simulators.profiles import loader

LABEL = "Model estimate, not validated on hardware"
PREFETCHER_NOTE = {
    "code": "ORYON_0x8154_PREFETCHER_UNMODELED",
    "uncertainty": "high",
    "note": "Irregular repeated pointer chasing: Oryon's proprietary 0x8154 correlation/replay prefetcher may "
            "hide much of this latency on real hardware. It is not modelled.",
}
ALIGNMENT_ADVISORY = ("{count} streams: if their arrays are 16 KB-aligned they share L1D sets "
                      "(use layout='aligned_16k' to model that)")
# The second half of a run is timed. A 680-entry ROB takes hundreds of iterations to fill and drain
# steadily; a shorter run reads faster than the loop really goes.
STEADY_ITERATIONS = 768
_CYCLE_BUDGET = 600_000  # kept well under the cycle simulator's cap


def _window(oracle) -> int:
    """Iterations to simulate. Long-latency loops settle sooner and would otherwise hit the cap."""
    if not oracle:
        return STEADY_ITERATIONS
    latency = oracle.stats.per_iteration("demand_latency")
    return max(oracle.default_iterations, min(STEADY_ITERATIONS, int(_CYCLE_BUDGET // max(1, latency))))


def evaluate(source: str = None, working_set_bytes: int = None, clock_mode: str = "boost_1c",
             abi: str = "classic_arm64", large_pages: bool = False, contiguous_pages: bool = False,
             layout="staggered", addresses: dict = None, asm: str = None) -> dict:
    """Study the hot loop of `source` (C++) or `asm`. Without addresses every access hits L1.

    status "unmodeled" means the loop cannot be timed honestly; diagnostics are still returned.
    """
    profile = regimes.configure(loader.get_profile("snapdragon-x-elite"), clock_mode, abi)
    if (source is None) == (asm is None):
        raise ValueError("give exactly one of source and asm")
    remarks, warnings = "", []
    if asm is None:
        compiled = compiler_driver.compile_kernel(source, profile, extra_flags=compare.ANALYSIS_FLAGS)
        asm, remarks, warnings = compiled.asm, compiled.stderr, compiled.warnings
    blocks = decode.parse(asm, profile)
    loop = aarch64_parser.hot_loop(blocks)
    if loop is None:
        raise ValueError("no loop found")

    ghz = profile["clock"]["peak_ghz"]
    result = {
        "label": LABEL, "status": "ok", "profile": profile["id"], "clock_mode": clock_mode, "clock_ghz": ghz,
        "abi": abi, "page_size_kib": profile["oryon_ext"]["memory"]["large_page_kib"] if large_pages else 4,
        "abi_report": regimes.arm64ec_report(blocks, loop, profile) if abi == "arm64ec" else None,
        "coherence_warnings": regimes.coherence_warnings(source, loop, profile),
        "hazards": [], "advisories": [], "disclosures": [],
        "loop": loop, "remarks": remarks, "compiler_warnings": warnings,
        "lines": compare.hot_loop_lines(asm, loop),
    }
    try:
        oracle = None
        if working_set_bytes or addresses:
            trace, footprint = traces.build(loop, profile, working_set_bytes, layout, addresses)
            result["hazards"] = traces.hazards(trace, profile["memory"]["l1d"]["ways"])
            if result["hazards"]:
                trace.line_step = 1  # lines can be evicted between touches: replay every iteration
            elif layout == "staggered" and not addresses and (n := traces.stream_count(loop)) >= 6:
                result["advisories"].append(ALIGNMENT_ADVISORY.format(count=n))
            if traces.pointer_chasing(loop):
                result["disclosures"].append(PREFETCHER_NOTE)
            oracle = memory.OryonOracle(profile, trace, footprint, large_pages, contiguous_pages)
        study = reu.simulate_loop(loop, profile, iterations=_window(oracle), memory=oracle)
    except trace_gen.AddressUnderivable:
        raise  # the caller can still time the loop with every access in L1
    except (model.UnmodeledInstruction, trace_gen.TraceUnknown) as error:
        return {**result, "status": "unmodeled", "reason": str(error)}

    sim = study.sim
    uops = OryonBackEnd(profile).expand(model.build_uops(loop.instructions, profile))
    # Bounds and counts come from the traffic of the timed run, which is in issue order. The oracle's
    # own statistics replay the addresses in program order and can move quite different amounts.
    seen = MemoryStats(sim.iterations, oracle.model.traffic) if oracle else None
    operating = roofline.point(loop.instructions, uops, seen, sim.cycles_per_iter, profile)
    sim.report[0]["bottleneck"] = operating["binding"]
    stats = None
    if oracle:
        t = seen
        stats = {name: round(t.per_iteration(name), 4) for name in
                 ("conflict_misses", "dtlb_misses", "page_walks", "l2_bytes", "slc_bytes", "dram_bytes")}
        stats["l1_hit_rate"] = round(t.traffic.l1_hit_rate, 4)
    return {
        **result, "study": study.label, "cycles_per_iter": sim.cycles_per_iter,
        "ns_per_iter": round(sim.cycles_per_iter / ghz, 4), "ipc": sim.ipc, "roofline": operating,
        "memory_per_iter": stats, "stalls": sim.stalls, "unmodeled": sim.unmodeled, "sim": sim,
        "peak_occupancy": dict(study.back_end.peak),
    }
