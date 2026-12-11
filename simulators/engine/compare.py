"""Original vs. optimized C++ kernel: predicted speedup and Verification Card.

By default nothing is executed. address_source="native" runs both kernels, sandboxed,
only to record their memory addresses; results are never checked, so
`functional_status` stays "not_run".
"""
import copy
import math
import re

from ..calibration import report as calibration_report
from ..frontend import aarch64_parser, compiler_driver
from ..profiles.loader import get_profile
from . import analytical, ooo_sim, trace_gen
from .memory import CacheHierarchyOracle, CacheModel

BASELINE_PROFILE = "llvm_cyclone_baseline"
DEFAULT_BAND = 0.25  # for profiles with no calibration report
MAX_BAND = 0.9       # keeps the low end of a range above zero
NOISE = 0.05
# -Rpass takes a single regex: a second flag would replace the first.
REMARK_FLAGS = ["-Rpass=loop-(vectorize|unroll)"]
# Line tables change no code; they let a remark be matched to the loop it describes.
ANALYSIS_FLAGS = REMARK_FLAGS + ["-gline-tables-only"]

_REMARK = re.compile(r":(\d+):(\d+): remark: (.*?) \[-Rpass")
_LOC = re.compile(r"\s*\.loc\s+\d+\s+(\d+)")

NESTED_LOOP = "Nested loop: simulated innermost hot loop; outer-loop tiling order is approximated"
PER_ITERATION = "Per-iteration estimate (element count unverified)"


class WorkUnknown(ValueError):
    """Elements per iteration cannot be established; pass work_per_iter."""


def note(code: str, message: str, severity: str = "warning") -> dict:
    """An approximation the model made, to be shown beside the result."""
    return {"code": code, "severity": severity, "message": message}


def merge_notes(before: list, after: list) -> list:
    """One entry per distinct note, marked with the kernel(s) it applies to."""
    merged = {}
    for side, notes in (("before", before), ("after", after)):
        for each in notes:
            key = (each["code"], each["message"])
            merged[key] = {**each, "side": "both" if key in merged else side}
    return list(merged.values())


def nested_notes(loop) -> list:
    return [note("NESTED_LOOP", NESTED_LOOP)] if getattr(loop, "depth", 0) > 1 else []


def hot_loop_lines(asm: str, loop) -> set:
    """Source lines (from `.loc`) of the instructions of `loop`; empty without line tables."""
    wanted, lines, current = {i.line_no for i in loop.instructions if i.line_no}, set(), None
    for number, text in enumerate(asm.splitlines(), 1):
        if found := _LOC.match(text):
            current = int(found[1])
        elif number in wanted and current:
            lines.add(current)
    return lines


def unknown_work(simd: bool, error: WorkUnknown, require_work: bool):
    """(work, source, notes) when elements per iteration cannot be proved.

    A loop with no vector instructions is taken as one element per iteration and says so: Clang did
    not unroll or vectorize it, so one is almost always right. With SIMD the count could be off by
    4 to 64 times, which would invert a comparison; there the caller must supply it.
    """
    if not simd:
        return 1, "assumed", [note("PER_ITERATION_ESTIMATE", f"{PER_ITERATION}: {error}. Assumed 1 element per "
                                   "iteration; enter work_per_iter to correct it")]
    if require_work:
        raise WorkUnknown(f"{error}; enter elements per iteration (work_per_iter) to continue") from error
    return None, "unknown", []


def with_memory_fallback(evaluate, working_set_bytes):
    """(result, working set used, reason the memory model was skipped or None).

    Only for addresses that are computed without loaded data. Pointer chasing still raises.
    """
    try:
        return evaluate(working_set_bytes), working_set_bytes, None
    except trace_gen.AddressUnderivable as exc:
        if working_set_bytes is None:
            raise
        return evaluate(None), None, str(exc)


def skipped_note(reason: str) -> dict:
    return note("memory_model_skipped", f"The selected working set was NOT modelled: {reason}. These figures assume "
                "all data is in L1 and are optimistic for larger data.")


# Conditions on which a loop goes round again, and the ones on which it leaves.
_STAY = ("ne", "lo", "cc", "lt", "ls", "le")
_LEAVE = ("eq", "hs", "cs", "ge", "hi", "gt")
_AGNOSTIC = {"and", "orr", "eor", "bic", "orn", "bif", "bit", "bsl", "mov", "mvn", "not"}
# Every vector operand of these has the lane width of the arrangement. Widening and narrowing
# operations are left out on purpose: their arrangement says nothing certain about the input.
_SAME_WIDTH = {"add", "sub", "mul", "mla", "mls", "neg", "abs", "addp", "smax", "smin", "umax", "umin",
               "cmeq", "cmgt", "cmge", "cmhi", "cmhs", "cmlt", "cmle", "cmtst", "shl", "sshr", "ushr", "sshl",
               "ushl", "ssra", "usra", "sqadd", "uqadd", "sqsub", "uqsub", "fadd", "fsub", "fmul", "fdiv",
               "fmla", "fmls", "fneg", "fabs", "fsqrt", "fmax", "fmin", "fmaxnm", "fminnm", "faddp", "fcmeq",
               "fcmgt", "fcmge", "fcmlt", "fcmle"}
_LANE_BYTES = {"b": 1, "h": 2, "s": 4, "d": 8}


def _control(loop):
    """(index of the flag setter that closes the loop, condition, stays-on-it) or None.

    Either the back edge is conditional, or the loop is rotated: it ends in `b` and has exactly one
    conditional branch out. Schedulers may put other instructions between the flags and the branch.
    """
    body = loop.instructions
    if not body:
        return None
    at = len(body) - 1
    if body[at].mnemonic == "b":
        inside = {block.label for block in loop.blocks}
        exits = [n for n, i in enumerate(body)
                 if i.is_branch and i.mnemonic.startswith(("b.", "cb", "tb")) and i.operands[-1] not in inside]
        if len(exits) != 1:
            return None
        at = exits[0]
    flags = [n for n, i in enumerate(body[:at]) if "nzcv" in i.dst_regs]
    if not body[at].mnemonic.startswith("b.") or not flags:
        return None
    return flags[-1], body[at].mnemonic[2:], at == len(body) - 1


def _counter_step(loop):
    """k for a loop closed by `subs r, r, #k` and a test for zero, else None."""
    control = _control(loop)
    if not control:
        return None
    flag, condition, stays = control
    ins = loop.instructions[flag]
    ops = ins.operands
    if ins.mnemonic != "subs" or condition != ("ne" if stays else "eq"):
        return None
    return int(ops[2][1:], 0) if len(ops) == 3 and ops[0] == ops[1] and ops[2].startswith("#") else None


def _immediate_add(ins, reg=None):
    """(source register, k) for `add rd, rs, #k` (rs == reg if given), else None."""
    ops = ins.operands
    if ins.mnemonic not in ("add", "adds") or len(ops) != 3 or not re.fullmatch(r"#\d+", ops[2]):
        return None
    if reg and ins.src_regs != [reg]:
        return None
    return (ins.src_regs[0], int(ops[2][1:])) if len(ins.src_regs) == 1 else None


def _compared_counter(loop):
    """(register, k) for a loop closed by `cmp` + conditional branch on a counter stepped by k."""
    body, control = loop.instructions, _control(loop)
    if not control:
        return None
    flag, condition, stays = control
    if body[flag].mnemonic != "cmp" or condition not in (_STAY if stays else _LEAVE):
        return None
    found = set()
    for reg in body[flag].src_regs:
        writes = [(n, i) for n, i in enumerate(body[:flag]) if reg in i.dst_regs]
        if not writes:
            continue  # the loop-invariant limit
        step = _immediate_add(writes[-1][1])
        if not step:
            return None
        counter = step[0]  # `reg` is the counter itself, or counter + constant
        updates = [i for i in body if counter in i.dst_regs]
        if len(updates) != 1 or not (own := _immediate_add(updates[0], counter)):
            return None
        found.add((counter, own[1]))
    return found.pop() if len(found) == 1 else None


def _address_advances(loop, counter=None, step=None):
    """[(load or store, bytes its address moves per iteration)] for the moving ones.

    None if any movement is unclear.
    """
    def advance(reg):
        if reg == counter:
            return step
        total = 0
        for ins in (i for i in loop.instructions if reg in i.dst_regs):
            if ins.writeback_reg == reg and re.fullmatch(r"#\d+", ins.operands[-1]):
                total += int(ins.operands[-1][1:])
            elif own := _immediate_add(ins, reg):
                total += own[1]
            else:
                return None
        return total

    moves = []
    for ins in (i for i in loop.instructions if i.is_load or i.is_store):
        if not ins.address_regs:
            return None
        base = advance(ins.address_regs[0])
        if base is None:
            return None
        if len(ins.address_regs) > 1:
            index = advance(ins.address_regs[1])
            shift = re.search(r"(?:lsl|[su]xt[wx]) #(\d+)\]", ", ".join(ins.operands))
            if index is None:
                return None
            base += index << (int(shift[1]) if shift else 0)
        if base:
            moves.append((ins, base))
    return moves


def _lane_widths(body, at):
    """Lane widths in bytes seen by whoever consumes (load) or produces (store) the vectors of body[at]."""
    ins, widths = body[at], set()
    order = body[at + 1:] + body[:at]  # one trip round the loop, starting after the access

    def note(other):
        if other.mnemonic in _SAME_WIDTH and other.arrangement:
            widths.add(_LANE_BYTES.get(other.arrangement[-1]))

    if ins.is_load:
        live = {r for r in ins.dst_regs if r.startswith("v")}
        for other in order:
            reads = live.intersection(other.src_regs)
            if reads:
                note(other)
            if reads and other.mnemonic in _AGNOSTIC:
                live.update(other.dst_regs)
            else:
                live.difference_update(other.dst_regs)
    else:
        wanted = {r for r in ins.src_regs if r.startswith("v") and r not in ins.address_regs}
        for other in reversed(order):
            writes = wanted.intersection(other.dst_regs)
            if not writes:
                continue
            wanted -= writes
            note(other)
            if other.mnemonic in _AGNOSTIC:
                wanted.update(r for r in other.src_regs if r.startswith("v"))
    return widths


def _element_bytes(body, ins):
    """Width of one element moved by a load or store, or None."""
    if re.match(r"(?:ld|st)[234]", ins.mnemonic):
        return None  # interleaved structures
    if re.match(r"(?:ld|st)1", ins.mnemonic):
        return _LANE_BYTES.get((ins.arrangement or "?")[-1])
    registers = 2 if ins.mnemonic in ("ldp", "stp", "ldnp", "stnp", "ldpsw") else 1
    if ins.operands[0][0] in "wx":
        return ins.access_bytes // registers
    widths = _lane_widths(body, next(n for n, i in enumerate(body) if i is ins))
    return widths.pop() if len(widths) == 1 else None


def _simd_lanes(loop):
    """Elements per iteration from how far each address moves and how wide its elements are.

    Every moving load and store must agree on the count.
    """
    counts = set()
    for ins, moved in _address_advances(loop) or []:
        width = _element_bytes(loop.instructions, ins)
        if not width or moved % width:
            return None
        counts.add(moved // width)
    return counts.pop() if len(counts) == 1 else None


def _counter_stride(loop, vector):
    """Elements per iteration read from the loop counter, or None if that cannot be trusted.

    Without vector instructions a `subs`-closed counter is taken as is. Otherwise the counter
    may count vectors or bytes rather than elements, so every advancing address must move by a
    whole number of bytes per counted step; with SIMD, by less than one 16 byte register.
    """
    step = _counter_step(loop)
    if step is not None and not vector:
        return step
    if step is not None:
        counter = loop.instructions[_control(loop)[0]].dst_regs[0]
    elif found := _compared_counter(loop):
        counter, step = found
    else:
        return None
    moves = _address_advances(loop, counter, step)
    if step < 2 or not moves:
        return None
    for _, moved in moves:
        if moved % step or (vector and moved // step >= 16):
            return None
    # A counter stepping by the access size with 1 byte per step is a byte offset, and one
    # that is itself a base address is a pointer: both count bytes.
    accesses = [i for i in loop.instructions if i.is_load or i.is_store]
    if max(i.access_bytes for i in accesses) > 1:
        if all(moved == step for _, moved in moves) or any(i.address_regs[0] == counter for i, _ in moves):
            return None
    return step


def _has_simd(loop):
    return any(i.arrangement for i in loop.instructions)


def _induction_stride(loop):
    """(elements per iteration, source) from the loop's own instructions, or None."""
    vector = _has_simd(loop)
    if stride := _counter_stride(loop, vector):
        return stride, "loop counter"
    if vector and (lanes := _simd_lanes(loop)):
        return lanes, "SIMD lanes"
    return None


def remark_factors(remarks: str) -> dict:
    """{(line, column): {"vector": n, "unroll": n}} for every loop Clang vectorized or unrolled."""
    factors = {}
    for line, column, message in _REMARK.findall(remarks):
        if not re.search(r"interleaved count|unrolled loop by a factor", message):
            continue  # e.g. "completely unrolled": that loop no longer exists
        entry = factors.setdefault((int(line), int(column)), {})
        if m := re.search(r"width: (\d+), interleaved count: (\d+)", message):
            entry["vector"] = max(entry.get("vector", 0), int(m[1]) * int(m[2]))
        elif m := re.search(r"interleaved loop \(interleaved count: (\d+)", message):
            entry["vector"] = max(entry.get("vector", 0), int(m[1]))
        elif m := re.search(r"unrolled loop by a factor of (\d+)", message):
            entry["unroll"] = int(m[1])
    return factors


def pick_remark(factors: dict, lines=None):
    """Elements per iteration from the remark(s) describing the hot loop, or None.

    With several transformed loops, a remark counts only if its line is one of the hot loop's.
    Without line tables, the remarks must agree.
    """
    pool = factors
    if len(factors) > 1 and lines:
        pool = {key: entry for key, entry in factors.items() if key[0] in lines}
    works = {entry.get("vector", 1) * entry.get("unroll", 1) for entry in pool.values()}
    return works.pop() if len(works) == 1 else None


def _resolve(loop, remarks: str, lines):
    factors = remark_factors(remarks)
    # An unroll factor alone counts copies of the source body, not elements: in a SIMD loop
    # (hand-written intrinsics, or a remark about the scalar tail) read the instructions instead.
    if factors and _has_simd(loop) and not any("vector" in e for e in factors.values()):
        if found := _induction_stride(loop):
            return found
        raise WorkUnknown("loop holds SIMD instructions but remarks give only an unroll factor")
    step = _counter_step(loop)
    if factors:
        work = pick_remark(factors, lines)
        if work is None:
            if found := _induction_stride(loop):
                return found
            raise WorkUnknown("several loops were transformed and none can be matched to the hot loop")
        if step is not None and step != work:
            if found := _induction_stride(loop):
                return found
            raise WorkUnknown(f"compiler remarks imply {work} elements but the loop counter steps by {step}")
        return work, "compiler remarks"
    if found := _induction_stride(loop):
        return found
    raise WorkUnknown("no vectorizer remarks (hand-written SIMD or unusual loop shape)")


def resolve_work(loop, remarks: str, lines=None):
    """(elements per hot-loop iteration, where the number came from, notes). Raises rather than guess."""
    work, source = _resolve(loop, remarks, lines)
    count = len(remark_factors(remarks))
    notes = [note("MULTIPLE_LOOPS", f"{count} loops were transformed; timed the hot loop, with elements per "
                  f"iteration from {source}")] if count > 1 else []
    return work, source, notes


def work_per_iteration(loop, remarks: str, lines=None):
    """(elements per hot-loop iteration, where the number came from). Raises rather than guess."""
    return resolve_work(loop, remarks, lines)[:2]


def _evaluate(source, profile, baseline, work, iterations, working_set, address_source, driver,
              require_work=True):
    compiled = compiler_driver.compile_kernel(source, profile, extra_flags=ANALYSIS_FLAGS)
    loop = aarch64_parser.hot_loop(aarch64_parser.parse_asm(compiled.asm, profile))
    if loop is None:
        raise ValueError("no loop found in the compiled kernel")
    notes = nested_notes(loop)
    if work is None:
        try:
            work, source_of_work, found = resolve_work(loop, compiled.stderr, hot_loop_lines(compiled.asm, loop))
            notes += found
        except WorkUnknown as exc:
            work, source_of_work, found = unknown_work(_has_simd(loop), exc, require_work)
            notes += found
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
        cycles_per_element = steady.cycles_per_iter / work if work else None
        point = {**steady.roofline, "binding": steady.binding_bottleneck, "cycles_per_element": cycles_per_element}
    else:
        steady = analytical.analyze(loop, profile)
        cycles_per_element = steady.cycles_per_iter / work if work else None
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
        "baseline_cycles_per_element": stock.cycles_per_iter / work if work else None,
        # The simulator has no native addresses, so it is compared with the in-core bound there.
        "model_disagreement": abs(sim.cycles_per_iter - steady.cycles_per_iter) / steady.cycles_per_iter,
        "warnings": compiled.warnings,
        "memory_warnings": trace_gen.coherence_warnings(source),
        "notes": notes,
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


def speedup_band(calibration: dict = None):
    """(+/- fraction for a predicted speedup, where it comes from)."""
    if not calibration:
        return DEFAULT_BAND, "default for a profile with no hardware calibration"
    band = math.ceil(calibration["mape_all_pct"] / 5 - 1e-9) * 0.05
    return (round(min(MAX_BAND, max(0.05, band)), 2),
            f"mean error over {calibration['kernels']} measured kernels, rounded up")


def _significant(value: float, up: bool) -> float:
    """Two significant figures, rounded outwards so the range is never narrowed."""
    step = 10.0 ** (math.floor(math.log10(value)) - 1)
    # the slack keeps 30.0002 from becoming 31
    units = math.ceil(value / step - 0.01) if up else math.floor(value / step + 0.01)
    return float(f"{units * step:.2g}")


class UnmodeledProcessor(ValueError):
    """The profile is registered but no engine models it yet."""


def profile_at(profile_name: str, clock_mode: str = "peak") -> dict:
    """The profile at its peak clock, or a copy at the thermally sustained clock."""
    if clock_mode not in ("peak", "sustained"):
        raise ValueError("mode must be 'peak' or 'sustained'")
    profile = get_profile(profile_name)
    if profile.get("lifecycle") == "stub":
        raise UnmodeledProcessor(f"{profile['id']} is a stub: its execution engine is not wired in yet, "
                                 "so this engine cannot predict it")
    if clock_mode == "sustained":
        factor = profile["clock"].get("sustained_thermal_factor")
        if not factor:
            raise ValueError(f"{profile['id']} has no sustained clock figure")
        profile = copy.deepcopy(profile)
        profile["clock"]["peak_ghz"] = round(profile["clock"]["peak_ghz"] * factor, 3)
    return profile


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
    band, source = speedup_band(calibration)
    return f"{head}, {where}. Speedup range is +/-{band:.0%} ({source}). {measured}{executed}"


def _check_sources(working_set_bytes, address_source, driver):
    if address_source not in ("symbolic", "native"):
        raise ValueError("address_source must be 'symbolic' or 'native'")
    if (address_source == "native") != (driver is not None):
        raise ValueError("native tracing runs code: it needs both address_source='native' and a driver")
    if address_source == "native" and working_set_bytes:
        raise ValueError("with native tracing the driver sets the working set")


def _oryon(profile_name: str):
    """`oryon.runner` if it models this processor, else None. Imported late: it builds on this module."""
    if get_profile(profile_name)["family"] != "snapdragon":
        return None
    from ..oryon import runner
    return runner


def predict(source: str, profile_name: str, work: int = None, working_set_bytes: int = None,
            address_source: str = "symbolic", driver: str = None, iterations: int = 16,
            clock_mode: str = "peak") -> dict:
    """Predicted cycles per element of one kernel. Arguments as for `compare`."""
    if _oryon(profile_name):
        raise UnmodeledProcessor("Oryon has no hardware calibration path; use compare or simulate_kernel")
    _check_sources(working_set_bytes, address_source, driver)
    profile, baseline = profile_at(profile_name, clock_mode), get_profile(BASELINE_PROFILE)
    side, _, _ = with_memory_fallback(
        lambda size: _evaluate(source, profile, baseline, work, iterations, size, address_source, driver),
        working_set_bytes)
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


def simulate_kernel(source: str, profile_name: str, work: int = None, working_set_bytes: int = None,
                    clock_mode: str = "peak", iterations: int = 16, max_events: int = 600) -> dict:
    """Everything known about one kernel's hot loop, for display. Runs nothing."""
    if oryon := _oryon(profile_name):
        return oryon.simulate_kernel(source, profile_name, work=work, working_set_bytes=working_set_bytes,
                                     clock_mode=clock_mode, max_events=max_events)
    profile = profile_at(profile_name, clock_mode)
    side, _, skipped = with_memory_fallback(
        lambda size: _evaluate(source, profile, get_profile(BASELINE_PROFILE), work, iterations, size,
                               "symbolic", None, require_work=False), working_set_bytes)
    work = side["elements_per_iter"]
    notes = [{**each, "side": "both"} for each in side["notes"] + ([skipped_note(skipped)] if skipped else [])]
    return {
        "approximations": notes,
        "profile": profile["id"], "clock_mode": clock_mode, "clock_ghz": profile["clock"]["peak_ghz"],
        "elements_per_iter": work,
        "cycles_per_element": _rounded(side["cycles_per_element"]),
        "cyclone_cycles_per_element": _rounded(side["baseline_cycles_per_element"]),
        "roofline": side["roofline"],
        "memory_warnings": side["memory_warnings"],
        "warnings": side["warnings"],
        **pipeline_view(side, profile, max_events),
    }


def _rounded(value, digits: int = 4):
    return None if value is None else round(value, digits)


def timeline_view(sim, max_events: int = 600) -> dict:
    """The first simulator events and the text of the instructions they belong to."""
    events, instructions = [], {}
    for event in sim.events:
        if event["kind"] not in ("fetch", "rename", "issue", "stall", "stage_enter") or len(events) >= max_events:
            continue
        instructions.setdefault(event["seq"], event["insn"])
        events.append({k: event[k] for k in ("c", "kind", "seq", "pipe", "latency", "reason") if k in event})
    return {"instructions": [{"seq": seq, "text": text} for seq, text in sorted(instructions.items())],
            "events": events}


def pipeline_view(side: dict, profile: dict, max_events: int = 600) -> dict:
    """Bounds, port pressure, stalls and the first simulator events of one evaluated kernel."""
    steady, sim = side["analytical"], side["sim"]
    return {
        "cycles_per_iter": steady.cycles_per_iter,
        "sim_cycles_per_iter": sim.cycles_per_iter,
        "ipc": steady.ipc,
        "instructions": steady.instructions,
        "bottleneck": side["binding"],
        "bounds": steady.bounds,
        "critical_chain": steady.critical_chain,
        "ports": [{"id": p["id"], "kind": p["kind"], "pressure_pct": steady.port_utilization[p["id"]]}
                  for p in profile["ports"]],
        "stalls": sim.stalls,
        "unmodeled": steady.unmodeled,
        "timeline": timeline_view(sim, max_events),
    }


def confidence(speedup: float, band: float = DEFAULT_BAND, assumed: bool = False) -> str:
    """`assumed`: a kernel's element count was not proved, so the verdict cannot be called High."""
    if speedup * (1 - band) > 1 or speedup * (1 + band) < 1:
        return "Medium" if assumed else "High"
    return "Medium" if abs(speedup - 1) > NOISE else "WithinNoise"


def compare(original_cpp: str, optimized_cpp: str, profile_name: str, work_per_iter=None,
            iterations: int = 16, working_set_bytes: int = None, address_source: str = "symbolic",
            driver: str = None, clock_mode: str = "peak") -> dict:
    """work_per_iter: optional (original, optimized) elements per hot-loop iteration.
    working_set_bytes: total array bytes; adds the memory hierarchy (symbolic addresses).
    address_source="native": run both kernels via `driver`, which defines `void archloop_run()`.
    """
    _check_sources(working_set_bytes, address_source, driver)
    if oryon := _oryon(profile_name):
        if address_source != "symbolic":
            raise ValueError("Oryon models synthesized addresses only")
        return oryon.compare(original_cpp, optimized_cpp, profile_name, work_per_iter=work_per_iter,
                             working_set_bytes=working_set_bytes, clock_mode=clock_mode)
    profile, baseline = profile_at(profile_name, clock_mode), get_profile(BASELINE_PROFILE)
    works = work_per_iter or (None, None)

    def both(size):  # the two kernels must be compared under the same memory assumption
        return (_evaluate(original_cpp, profile, baseline, works[0], iterations, size, address_source, driver),
                _evaluate(optimized_cpp, profile, baseline, works[1], iterations, size, address_source, driver))

    (before, after), working_set_bytes, skipped = with_memory_fallback(both, working_set_bytes)
    model_notes = merge_notes(before["notes"], after["notes"])
    if skipped:
        model_notes.insert(0, {**skipped_note(skipped), "side": "both"})
    assumed = "assumed" in (before["work_source"], after["work_source"])

    if before["total_cycles"]:  # traced: compare whole calls
        speedup = before["total_cycles"] / after["total_cycles"]
    else:
        speedup = before["cycles_per_element"] / after["cycles_per_element"]
    stock_speedup = before["baseline_cycles_per_element"] / after["baseline_cycles_per_element"]

    def over(side):
        return round(100 * (side["baseline_cycles_per_element"] / side["cycles_per_element"] - 1), 1)

    calibration = calibration_report.summary_for(profile["id"])
    band, band_source = speedup_band(calibration)
    card = {
        "functional_status": "not_run",
        "predicted_speedup_range": [_significant(speedup * (1 - band), up=False),
                                    _significant(speedup * (1 + band), up=True)],
        "speedup_band_pct": round(100 * band),
        "speedup_band_source": band_source,
        "directional_confidence": confidence(speedup, band, assumed),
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
        "approximations": model_notes,
        "pipelines": {"before": pipeline_view(before, profile), "after": pipeline_view(after, profile)},
    }
