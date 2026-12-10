"""Original vs. optimized C++ kernel: predicted speedup and Verification Card.

Nothing is executed, so `functional_status` is always "not_run".
"""
import re

from ..frontend import aarch64_parser, compiler_driver
from ..profiles.loader import get_profile
from . import analytical, ooo_sim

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


def _evaluate(source, profile, baseline, work, iterations):
    compiled = compiler_driver.compile_kernel(source, profile, extra_flags=REMARK_FLAGS)
    loop = aarch64_parser.hot_loop(aarch64_parser.parse_asm(compiled.asm, profile))
    if loop is None:
        raise ValueError("no loop found in the compiled kernel")
    if work is None:
        work, source_of_work = work_per_iteration(loop, compiled.stderr)
    else:
        source_of_work = "caller"
    steady = analytical.analyze(loop, profile)
    sim = ooo_sim.simulate(loop, profile, iterations=iterations)
    stock = analytical.analyze(loop, baseline)
    return {
        "elements_per_iter": work,
        "work_source": source_of_work,
        "analytical": steady,
        "sim": sim,
        "cycles_per_element": steady.cycles_per_iter / work,
        "baseline_cycles_per_element": stock.cycles_per_iter / work,
        "model_disagreement": abs(sim.cycles_per_iter - steady.cycles_per_iter) / steady.cycles_per_iter,
        "warnings": compiled.warnings,
    }


def confidence(speedup: float) -> str:
    if speedup * (1 - BAND) > 1 or speedup * (1 + BAND) < 1:
        return "High"
    return "Medium" if abs(speedup - 1) > NOISE else "WithinNoise"


def compare(original_cpp: str, optimized_cpp: str, profile_name: str, work_per_iter=None,
            iterations: int = 16) -> dict:
    """work_per_iter: optional (original, optimized) elements per hot-loop iteration."""
    profile, baseline = get_profile(profile_name), get_profile(BASELINE_PROFILE)
    works = work_per_iter or (None, None)
    before = _evaluate(original_cpp, profile, baseline, works[0], iterations)
    after = _evaluate(optimized_cpp, profile, baseline, works[1], iterations)

    speedup = before["cycles_per_element"] / after["cycles_per_element"]
    stock_speedup = before["baseline_cycles_per_element"] / after["baseline_cycles_per_element"]

    def over(side):
        return round(100 * (side["baseline_cycles_per_element"] / side["cycles_per_element"] - 1), 1)

    card = {
        "functional_status": "not_run",
        "predicted_speedup_range": [round(speedup * (1 - BAND), 3), round(speedup * (1 + BAND), 3)],
        "directional_confidence": confidence(speedup),
        "bottleneck_before": before["analytical"].binding_bottleneck,
        "bottleneck_after": after["analytical"].binding_bottleneck,
        "calibration_note": (
            f"Steady-state model of {profile['core_name']} with all data in L1, +/-{BAND:.0%} band. "
            "Not measured on hardware; kernels were not executed."),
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
    }

    def summary(side):
        return {"elements_per_iter": side["elements_per_iter"],
                "cycles_per_element": round(side["cycles_per_element"], 4),
                "analytical": side["analytical"].to_dict(),
                "sim_cycles_per_iter": side["sim"].cycles_per_iter}

    return {
        "profile": profile["id"], "speedup": round(speedup, 3), "verification_card": card,
        "original": summary(before), "optimized": summary(after),
        "trace": after["sim"].trace(card),
        "warnings": sorted(set(before["warnings"] + after["warnings"])),
    }
