"""Original vs. optimized C++ kernel: predicted speedup and Verification Card.

By default nothing is executed. address_source="native" runs both kernels, sandboxed,
only to record their memory addresses; results are never checked, so
`functional_status` stays "not_run".
"""
import re

from ..calibration import report as calibration_report
from ..frontend import aarch64_parser, compiler_driver
from ..profiles.loader import get_profile
from . import analytical, ooo_sim, trace_gen
from .memory import CacheHierarchyOracle, CacheModel

BASELINE_PROFILE = "llvm_cyclone_baseline"
BAND = 0.15
NOISE = 0.05
# -Rpass takes a single regex: a second flag would replace the first.
REMARK_FLAGS = ["-Rpass=loop-(vectorize|unroll)"]

_REMARK = re.compile(r":(\d+):(\d+): remark: (.*?) \[-Rpass")


class WorkUnknown(ValueError):
    """Elements per iteration cannot be established; pass work_per_iter."""


def _counter_step(loop):
    """k for a loop closed by `subs r, r, #k; b.ne`, else None."""
    body = loop.instructions
    if len(body) < 2 or body[-1].mnemonic != "b.ne" or body[-2].mnemonic != "subs":
        return None
    ops = body[-2].operands
    return int(ops[2][1:], 0) if len(ops) == 3 and ops[0] == ops[1] and ops[2].startswith("#") else None


def work_per_iteration(loop, remarks: str):
    """(elements per hot-loop iteration, where the number came from). Raises rather than guess."""
    factors = {}  # source location -> {"vector": n, "unroll": n}
    for line, column, message in _REMARK.findall(remarks):
        if not re.search(r"interleaved count|unrolled loop by a factor", message):
            continue  # e.g. "completely unrolled": that loop no longer exists
        entry = factors.setdefault((line, column), {})
        if m := re.search(r"width: (\d+), interleaved count: (\d+)", message):
            entry["vector"] = max(entry.get("vector", 0), int(m[1]) * int(m[2]))
        elif m := re.search(r"interleaved loop \(interleaved count: (\d+)", message):
            entry["vector"] = max(entry.get("vector", 0), int(m[1]))
        elif m := re.search(r"unrolled loop by a factor of (\d+)", message):
            entry["unroll"] = int(m[1])
    step = _counter_step(loop)
    if len(factors) > 1:
        raise WorkUnknown("several loops were transformed; cannot tell which one is hot")
    if factors:
        entry = next(iter(factors.values()))
        work = entry.get("vector", 1) * entry.get("unroll", 1)
        if step is not None and step != work:
            raise WorkUnknown(f"compiler remarks imply {work} elements but the loop counter steps by {step}")
        return work, "compiler remarks"
    vector = any(i.arrangement for i in loop.instructions)
    if step is not None and not vector:
        return step, "loop counter"
    raise WorkUnknown("no vectorizer remarks (hand-written SIMD or unusual loop shape)")


def _evaluate(source, profile, baseline, work, iterations, working_set, address_source, driver):
    compiled = compiler_driver.compile_kernel(source, profile, extra_flags=REMARK_FLAGS)
    loop = aarch64_parser.hot_loop(aarch64_parser.parse_asm(compiled.asm, profile))
    if loop is None:
        raise ValueError("no loop found in the compiled kernel")
    if work is None:
        work, source_of_work = work_per_iteration(loop, compiled.stderr)
    else:
        source_of_work = "caller"
    stock = analytical.analyze(loop, baseline)

    point, total_cycles, oracle = None, None, None
    if address_source == "native":
        steady = analytical.analyze(loop, profile)
        point, total_cycles = _native_point(source, driver, loop, steady, work, profile)
        cycles_per_element = point["cycles_per_element"]
    elif working_set:
        trace = trace_gen.symbolic_trace(loop, profile, working_set)
        oracle = CacheHierarchyOracle(profile, trace)
        steady = analytical.analyze(loop, profile, memory=oracle.stats, trace=trace)
        cycles_per_element = steady.cycles_per_iter / work
        point = {**steady.roofline, "binding": steady.binding_bottleneck, "cycles_per_element": cycles_per_element}
    else:
        steady = analytical.analyze(loop, profile)
        cycles_per_element = steady.cycles_per_iter / work
    sim = ooo_sim.simulate(loop, profile, iterations=None if oracle else iterations, oracle=oracle)

    return {
        "elements_per_iter": work,
        "work_source": source_of_work,
        "analytical": steady,
        "sim": sim,
        "roofline": point,
        "binding": point["binding"] if point else steady.binding_bottleneck,
        "cycles_per_element": cycles_per_element,
        "total_cycles": total_cycles,
        "baseline_cycles_per_element": stock.cycles_per_iter / work,
        # The simulator has no native addresses, so it is compared with the in-core bound there.
        "model_disagreement": abs(sim.cycles_per_iter - steady.cycles_per_iter) / steady.cycles_per_iter,
        "warnings": compiled.warnings,
        "memory_warnings": trace_gen.coherence_warnings(source),
    }


def _native_point(source, driver, loop, steady, work, profile):
    """Time one traced call as max(in-core work, bytes over each link, overlapped miss latency)."""
    trace = trace_gen.native_trace(source, driver, profile)
    traffic = trace.replay(CacheModel(profile))
    loaded_per_iter = sum(i.access_bytes for i in loop.instructions if i.is_load)
    if not loaded_per_iter or not trace.load_bytes:
        raise WorkUnknown("the hot loop or the traced call loads nothing; total work cannot be established")
    elements = trace.load_bytes / loaded_per_iter * work

    bounds = analytical.hierarchy_bounds(traffic.l2_bytes, traffic.slc_bytes, traffic.dram_bytes,
                                         traffic.demand_latency, profile)
    bounds = {steady.binding_bottleneck: steady.cycles_per_iter / work * elements, **bounds}
    binding = max(bounds, key=bounds.get)
    cycles = bounds[binding]
    level = None
    if binding == "memory_latency":
        misses = {k: v for k, v in traffic.demand_by_level.items() if v}
        level = max(misses, key=misses.get) if misses else None
    flops = analytical.flops_per_iteration(loop.instructions) / work * elements
    point = analytical.roofline(cycles, binding, flops, traffic.dram_bytes, profile, level)
    point.update(binding=binding, cycles_per_element=cycles / elements, elements=round(elements),
                 dram_bytes=traffic.dram_bytes, l1_hit_rate=round(traffic.l1_hit_rate, 4))
    return point, cycles


def _note(profile, working_set, address_source, calibration=None):
    head = f"Steady-state model of {profile['core_name']}"
    if address_source == "native":
        where = ("memory traffic from a sandboxed run on this host; time is the largest of the in-core and "
                 "bandwidth bounds, so miss latency inside dependency chains is not included")
    elif working_set:
        where = (f"{working_set} byte working set with synthesized addresses; overlap of misses is limited only by "
                 "the load queue, which is optimistic for random access")
    else:
        where = "all data in L1"
    executed = "" if address_source == "native" else " Kernels were not executed."
    if calibration:
        measured = f"These kernels were not timed. {calibration_report.sentence(calibration)}"
    else:
        measured = "Not measured on hardware."
    return f"{head}, {where}, +/-{BAND:.0%} band. {measured}{executed}"


def _check_sources(working_set_bytes, address_source, driver):
    if address_source not in ("symbolic", "native"):
        raise ValueError("address_source must be 'symbolic' or 'native'")
    if (address_source == "native") != (driver is not None):
        raise ValueError("native tracing runs code: it needs both address_source='native' and a driver")
    if address_source == "native" and working_set_bytes:
        raise ValueError("with native tracing the driver sets the working set")


def predict(source: str, profile_name: str, work: int = None, working_set_bytes: int = None,
            address_source: str = "symbolic", driver: str = None, iterations: int = 16) -> dict:
    """Predicted cycles per element of one kernel. Arguments as for `compare`."""
    _check_sources(working_set_bytes, address_source, driver)
    side = _evaluate(source, get_profile(profile_name), get_profile(BASELINE_PROFILE), work, iterations,
                     working_set_bytes, address_source, driver)
    # With native addresses the simulator only sees the in-core loop, so it has no figure to offer.
    simulated = None if address_source == "native" else side["sim"].cycles_per_iter / side["elements_per_iter"]
    return {
        "cycles_per_element": side["cycles_per_element"],
        "sim_cycles_per_element": simulated,
        "cyclone_cycles_per_element": side["baseline_cycles_per_element"],
        "binding": side["binding"],
        "roofline": side["roofline"],
        "elements_per_iter": side["elements_per_iter"],
    }


def confidence(speedup: float) -> str:
    if speedup * (1 - BAND) > 1 or speedup * (1 + BAND) < 1:
        return "High"
    return "Medium" if abs(speedup - 1) > NOISE else "WithinNoise"


def compare(original_cpp: str, optimized_cpp: str, profile_name: str, work_per_iter=None,
            iterations: int = 16, working_set_bytes: int = None, address_source: str = "symbolic",
            driver: str = None) -> dict:
    """work_per_iter: optional (original, optimized) elements per hot-loop iteration.
    working_set_bytes: total array bytes; adds the memory hierarchy (symbolic addresses).
    address_source="native": run both kernels via `driver`, which defines `void archloop_run()`.
    """
    _check_sources(working_set_bytes, address_source, driver)
    memory_args = (working_set_bytes, address_source, driver)
    profile, baseline = get_profile(profile_name), get_profile(BASELINE_PROFILE)
    works = work_per_iter or (None, None)
    before = _evaluate(original_cpp, profile, baseline, works[0], iterations, *memory_args)
    after = _evaluate(optimized_cpp, profile, baseline, works[1], iterations, *memory_args)

    if before["total_cycles"]:  # traced: compare whole calls
        speedup = before["total_cycles"] / after["total_cycles"]
    else:
        speedup = before["cycles_per_element"] / after["cycles_per_element"]
    stock_speedup = before["baseline_cycles_per_element"] / after["baseline_cycles_per_element"]

    def over(side):
        return round(100 * (side["baseline_cycles_per_element"] / side["cycles_per_element"] - 1), 1)

    calibration = calibration_report.summary_for(profile["id"])
    card = {
        "functional_status": "not_run",
        "predicted_speedup_range": [round(speedup * (1 - BAND), 3), round(speedup * (1 + BAND), 3)],
        "directional_confidence": confidence(speedup),
        "bottleneck_before": before["binding"],
        "bottleneck_after": after["binding"],
        "calibration_note": _note(profile, working_set_bytes, address_source, calibration),
        "work_per_iter": {"original": before["elements_per_iter"], "optimized": after["elements_per_iter"],
                          "source": [before["work_source"], after["work_source"]]},
        "cyclone_comparison": {
            "original_cycles_per_element": round(before["baseline_cycles_per_element"], 4),
            "optimized_cycles_per_element": round(after["baseline_cycles_per_element"], 4),
            "implied_speedup": round(stock_speedup, 3),
            "overprediction_pct_original": over(before),
            "overprediction_pct_optimized": over(after),
        },
        "model_agreement": {"original_pct_diff": round(100 * before["model_disagreement"], 2),
                            "optimized_pct_diff": round(100 * after["model_disagreement"], 2)},
        "memory_warnings": sorted(set(before["memory_warnings"] + after["memory_warnings"])),
        "roofline": {"before": before["roofline"], "after": after["roofline"]} if before["roofline"] else None,
        "calibration": calibration,
    }

    def summary(side):
        return {"elements_per_iter": side["elements_per_iter"],
                "cycles_per_element": round(side["cycles_per_element"], 4),
                "analytical": side["analytical"].to_dict(), "roofline": side["roofline"],
                "sim_cycles_per_iter": side["sim"].cycles_per_iter}

    return {
        "profile": profile["id"], "speedup": round(speedup, 3), "verification_card": card,
        "original": summary(before), "optimized": summary(after),
        "trace": after["sim"].trace(card),
        "warnings": sorted(set(before["warnings"] + after["warnings"])),
    }
