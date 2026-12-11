"""Hazard badges, the error-budget regime and the calibration disclosure for one Oryon result.

Badges describe what is in the compiled hot loop or what the simulation hit. The error bands are
estimates from the profile, not measurements.
"""
from simulators.engine import model
from simulators.oryon import traces
from simulators.oryon.backend import OryonBackEnd

_STRUCTURE = ("ld3", "ld4", "st3", "st4")
CONFLICT_MISSES = 0.5  # measured per iteration, above which the way-stride badge is raised


def _badge(code, title, severity, message, fix=None, cycles=0) -> dict:
    return {"code": code, "title": title, "severity": severity, "message": message, "fix": fix, "cycles": cycles}


def _zero_immediate(instruction) -> bool:
    if instruction.mnemonic not in ("movi", "mov") or len(instruction.operands) != 2:
        return False
    value = instruction.operands[1]
    return value.startswith("#") and not value[1:].strip("0.x")


def badges(result: dict, profile: dict, working_set_bytes: int = None) -> list:
    """`result` is what `oryon.engine.evaluate` returned for one kernel."""
    instructions = result["loop"].instructions
    stalls = result.get("stalls", {})
    memory = profile["memory"]
    conflicts = (result.get("memory_per_iter") or {}).get("conflict_misses", 0)
    out = []

    if traces.HAZARD in result["hazards"]:
        out.append(_badge(traces.HAZARD, "16 KB L1D Way-Stride Conflict", "warning",
                          f"{memory['l1d']['ways']} or more streams share L1D sets because their addresses are a "
                          "multiple of 16 KB apart.", "offset the arrays or the stride by at least one 64 B line"))
    elif conflicts >= CONFLICT_MISSES:  # more lines per set than ways, though never all in flight together
        out.append(_badge(traces.HAZARD, "16 KB L1D Way-Stride Conflict", "warning",
                          f"The simulation measured {conflicts} L1D conflict misses per iteration: more arrays map "
                          f"to the same sets than the {memory['l1d']['ways']} ways hold.",
                          "pack the arrays contiguously instead of aligning each to 16 KB"))
    elif result["advisories"]:
        out.append(_badge(traces.HAZARD, "16 KB L1D Way-Stride Conflict", "info", result["advisories"][0],
                          "keep array bases off the same 16 KB offset"))

    rules = memory["stlf_rules"]
    if stalls.get("STLF_64B_FAIL"):
        cycles = rules["multi_store_cross_64b_fail_cycles"]
        out.append(_badge("STLF_64B_CLIFF", "40+ Cycle Cross-64B STLF Cliff", "warning",
                          "A load overlaps an earlier store across a 64 B boundary and cannot forward.",
                          "align the stored and reloaded data inside one 64 B line", cycles))
    if stalls.get("STLF_MERGE_FAIL"):
        cycles = profile["oryon_ext"]["memory"]["stlf_merge_cycles"]
        out.append(_badge("STLF_NARROW_MERGE", f"{cycles}c Unsupported Narrow-Store Merge", "warning",
                          "A load needs bytes from several narrow stores, or from a store and the cache.",
                          "store with the same width the next load reads", cycles))

    structured = [i for i in instructions if i.mnemonic in _STRUCTURE]
    if structured:
        uops = OryonBackEnd(profile).expand(model.build_uops(instructions, profile))
        count = sum(1 for u in uops if u.slots and u.instructions[-1] in structured)
        names = ", ".join(sorted({i.mnemonic.upper() for i in structured}))
        out.append(_badge("LD34_UOP_EXPLOSION", "LD3/LD4 uOp Explosion (Refactor AoS -> SoA)", "warning",
                          f"{names} in the hot loop: {count} cracked uops per iteration.",
                          "store each field in its own array and use LD1/LDP"))

    zeros = [i for i in instructions if _zero_immediate(i)]
    if zeros:
        out.append(_badge("ZERO_IDIOM_PORT_WASTE", "MOVI #0 / Constant-Zero Port Waste (Hoist Zero Register)",
                          "warning", f"{len(zeros)} zeroing instruction(s) inside the loop take an execution port "
                          "on Oryon.", "create the zero once before the loop and reuse the register"))

    reach = memory["l1_dtlb_entries"] * memory["page_size_kb"]
    stats = result.get("memory_per_iter")
    if result["page_size_kib"] == 4 and (working_set_bytes or 0) > reach * 1024 and stats and stats["dtlb_misses"]:
        out.append(_badge("DTLB_896KB_WALL", f"{reach} KB 4 KB-Page DTLB Wall (Consider 2 MB Large Pages)", "warning",
                          f"The working set exceeds the L1 DTLB reach: {stats['dtlb_misses']} DTLB misses per "
                          "iteration.", "allocate with 2 MB large pages"))

    if any(i.mnemonic in ("sdiv", "udiv") for i in instructions):
        out.append(_badge("SDIV_VECTORIZATION_TRAP", "LLVM #170821 SDIV Vectorization Trap", "warning",
                          "Integer division in the hot loop: AArch64 has no vector integer divide, so it runs as "
                          "scalar SDIV/UDIV.", "divide by a constant, precompute a reciprocal, or hoist the division"))

    for warning in result["coherence_warnings"]:
        tiers = warning["latency_ns"]
        span = {name: f"{low}–{high} ns" for name, (low, high) in tiers.items()}
        out.append(_badge("CLUSTER_COHERENCE_CLIFF", "3-Tier Cluster Coherence Cliff", "warning",
                          f"Found {warning['trigger']}. A contended line costs {span['intra_cluster']} within a "
                          f"cluster, {span['adjacent_cluster']} to an adjacent one and {span['distant_cluster']} to "
                          "a distant one. Not simulated.", "keep each thread's data on its own lines"))
    return out


def regime(result: dict, profile: dict, clock_mode: str, working_set_bytes: int = None) -> str:
    """Which error band applies to one kernel."""
    memory = profile["memory"]
    if result["coherence_warnings"] or clock_mode != "boost_1c":
        return "multicore_sustained"
    size = working_set_bytes or 0
    if size > memory["l2"]["size_kib"] * 1024 or traces.pointer_chasing(result["loop"]):
        return "dram_irregular"
    return "l2_tiled" if size > memory["l1d"]["size_kib"] * 1024 else "l1_compute"


def error_budget(regimes: list, profile: dict) -> dict:
    """The widest band among the kernels, with the whole table for display."""
    table = profile["oryon_ext"]["error_budget"]
    order = [row["regime"] for row in table]
    active = max(regimes, key=order.index)
    row = table[order.index(active)]
    return {"regime": active, "label": row["label"], "error_pct": row["error_pct"], "bands": table,
            "source": "estimate, not measured on hardware"}
