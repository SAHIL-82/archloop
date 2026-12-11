"""Runtime regimes: clock, Windows ARM64EC ABI, and cross-cluster coherence warnings."""
import copy
import re

from simulators.oryon import schedule

CLOCK_MODES = {"boost_1c": "boost_1_2_core", "all_core_peak": "all_core", "sustained_ultrabook": "sustained_ultrabook"}
ABIS = ("classic_arm64", "arm64ec")
_EXCLUSIVE = re.compile(r"^(ld|st)(a|l)?x(r|p)[bh]?$")
_SHARED_SOURCE = re.compile(r"std::(atomic|thread|jthread|mutex)|#\s*pragma\s+omp|__atomic_|__sync_|_Atomic")


def configure(profile: dict, clock_mode: str = "boost_1c", abi: str = "classic_arm64") -> dict:
    """A copy of the profile at the selected clock and ABI."""
    if clock_mode not in CLOCK_MODES:
        raise ValueError(f"clock_mode must be one of {', '.join(CLOCK_MODES)}")
    if abi not in ABIS:
        raise ValueError(f"abi must be one of {', '.join(ABIS)}")
    out = copy.deepcopy(profile)
    out["clock"]["peak_ghz"] = profile["oryon_ext"]["clocks_ghz"][CLOCK_MODES[clock_mode]]
    if abi == "arm64ec":
        out["isa"]["target_triple"] = profile["oryon_ext"]["regimes"]["arm64ec"]["target_triple"]
    return out


def arm64ec_report(blocks: list, loop, profile: dict) -> dict:
    """Register ceiling check, register pressure and indirect-call overhead. Raises on forbidden registers."""
    rules = profile["oryon_ext"]["regimes"]["arm64ec"]
    banned = {f"v{n}" for n in range(rules["neon_registers"], 32)} | set(rules["reserved_gprs"])
    code = [i for b in blocks for i in b.instructions]
    for i in code:
        if used := banned & set(i.dst_regs + i.src_regs):
            raise ValueError(f"ARM64EC cannot use {', '.join(sorted(used))}: {i.raw_line.strip()}")

    registers = {r for i in getattr(loop, "instructions", []) for r in i.dst_regs + i.src_regs}
    neon = sum(r.startswith("v") for r in registers)
    gprs = sum(r.startswith("x") for r in registers)
    # Each checked call is `blr <checker>` then `blr <target>`; generated thunks are not user calls.
    calls = [i for b in blocks if "thunk" not in (b.symbol or "") for i in b.instructions if i.mnemonic == "blr"]
    checked = any("__os_arm64x_check_icall" in i.raw_line for i in code)
    sites = len(calls) // 2 if checked else 0
    return {
        "neon_registers_available": rules["neon_registers"], "neon_registers_used_in_loop": neon,
        "gprs_available": rules["gprs"], "gprs_used_in_loop": gprs,
        "register_tile_pressure": neon >= rules["neon_registers"] - 2 or gprs >= rules["gprs"] - 2,
        "indirect_call_sites": sites,
        "icall_check_cycles_per_call_estimate": rules["icall_check_cycles"] if sites else 0,
    }


def coherence_warnings(source: str, loop, profile: dict) -> list:
    """Static latency tiers for shared data. No multicore timing is simulated."""
    instructions = getattr(loop, "instructions", loop) or []
    atomic = any(schedule.ATOMIC.match(i.mnemonic) or _EXCLUSIVE.match(i.mnemonic) for i in instructions)
    if not atomic and not _SHARED_SOURCE.search(source or ""):
        return []
    return [{"code": "ORYON_CLUSTER_COHERENCE_CLIFF",
             "trigger": "atomic instructions in the loop" if atomic else "threading or atomics in the source",
             "latency_ns": profile["oryon_ext"]["regimes"]["coherence_ns"],
             "note": "A contended line costs this much per transfer, by where the other core is. Not simulated."}]
