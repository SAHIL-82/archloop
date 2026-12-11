"""A C++ kernel end to end on an x86 target. Mirrors `simulators.engine.compare`.

compile -> hot loop -> in-core bound -> cache hierarchy -> load/store hazards -> roofline.
Nothing is executed. The pipeline timeline comes from the tracer, which assumes every access
hits L1; memory costs appear only in the analytical result and the roofline.

cycles per iteration = max(in-core, link bandwidth, miss latency, store-forwarding chain)
                       + 4K-aliasing stalls
"""
import copy
import dataclasses
import re

from simulators.engine import compare as mseries
from simulators.engine.trace_gen import TraceUnknown, coherence_warnings
from simulators.x86 import (asm_parser, cache_sim, facile_engine, lsu_hazards, profile_loader, roofline,
                            uica_tracer, uops_db, x86_compiler)

LAYOUT_BYTES = 16 * 1024  # used only to find hazards when no working set is given


def profile_at(profile_name: str, clock_mode: str = "peak") -> dict:
    if clock_mode not in ("peak", "sustained"):
        raise ValueError("mode must be 'peak' or 'sustained'")
    profile = profile_loader.get_profile(profile_name)
    if clock_mode == "sustained":
        factor = profile["clock"].get("sustained_thermal_factor")
        if not factor:
            raise ValueError(f"{profile['id']} has no sustained clock figure")
        profile = copy.deepcopy(profile)
        profile["clock"]["peak_ghz"] = round(profile["clock"]["peak_ghz"] * factor, 3)
    return profile


def _constant_step(instruction):
    """k for `inc r` or `add r, k` with k > 0, else None."""
    ops = instruction.operands
    if instruction.mnemonic == "inc" and len(ops) == 1:
        return 1
    if instruction.mnemonic == "add" and len(ops) == 2 and ops[1].kind == "IMM" and (ops[1].value or 0) > 0:
        return ops[1].value
    return None


def _register_advance(body):
    """(wide, advance): the 64-bit parent of each register name, and its constant change per iteration.

    advance(name) is 0 for a register the loop never writes, and None if it changes any other way.
    """
    wide = {}  # any register name -> its 64-bit parent
    for ins in body:
        for name in [o.reg for o in ins.operands if o.reg] + ([ins.mem.base, ins.mem.index] if ins.mem else []):
            if name and (found := uops_db.register(name)):
                wide[name] = found[0]

    def advance(name):
        reg = wide.get(name, name)
        writes = [i for i in body if i.operands and i.operands[0].reg and wide[i.operands[0].reg] == reg
                  and i.mnemonic not in ("cmp", "test")]
        if not writes:
            return 0
        return _constant_step(writes[0]) if len(writes) == 1 else None

    return wide, advance


def _induction_stride(loop):
    """Elements per iteration read from the loop's element counter, or None.

    The counter is a register stepped by a constant that indexes memory or is tested to leave the loop.

    The counter may count vectors or bytes rather than elements, so every advancing address must
    move by a whole number of bytes per counted step; with SIMD, by less than one 16 byte register.
    """
    body = loop.instructions
    wide, advance = _register_advance(body)

    found = set()
    for ins in body:
        if ins.mem and ins.mem.index and (ins.is_load or ins.is_store) and (k := advance(ins.mem.index)):
            found.add((wide[ins.mem.index], k))
    for first, branch in zip(body, body[1:]):
        if first.mnemonic != "cmp" or not branch.is_branch or branch.mnemonic == "jmp":
            continue
        for operand in first.operands:
            if operand.reg and (k := advance(operand.reg)):
                found.add((wide[operand.reg], k))
    if len(found) != 1:
        return None
    _, step = found.pop()

    moves, widths = [], []
    for ins in body:
        if not (ins.mem and (ins.is_load or ins.is_store)):
            continue
        base = advance(ins.mem.base) if ins.mem.base else 0
        index = advance(ins.mem.index) if ins.mem.index else 0
        if base is None or index is None:
            return None
        if moved := base + index * ins.mem.scale:
            moves.append(moved)
            widths.append((ins.mem.width or 0) // 8)
    if step < 2 or not moves:
        return None
    if any(moved % step or (_packed_registers(body) and moved // step >= 16) for moved in moves):
        return None
    if max(widths) > 1 and all(moved == step for moved in moves):
        return None  # the counter is a byte offset
    return step


def _packed_registers(body) -> bool:
    return any(o.kind in uops_db.VECTOR_KINDS for i in body for o in i.operands)


def _packed(loop) -> bool:
    """Does the loop run packed (not scalar) vector instructions?"""
    return any(any(o.kind in uops_db.VECTOR_KINDS for o in i.operands) and re.match(r"v?p|.*p[sd]$", i.mnemonic)
               for i in loop.instructions)


# Mnemonics whose lanes are not those of the data they read: widening, narrowing, interleaving, masks.
_REARRANGING = re.compile(r"punpck|pack|pmul(?:u?dq)|pmadd|psadbw|pmov|pshuf|palignr|pmaskmov|cvt|pinsr|pextr|"
                          r"extract|insert|broadcast|gather|scatter")
# Moves and bitwise operations: every lane width sees the same bits.
_BITWISE = re.compile(r"mov(?:dq[au]\d*|[au]p[sd]|ntdqa?)$|lddqu$|p(?:and|andn|or|xor)[dq]?$")
_PACKED_LANE = re.compile(r"p[a-z0-9]*([bwdq])$")
_LANE = {"b": 1, "w": 2, "d": 4, "q": 8}


def _lane_bytes(mnemonic: str):
    """Width in bytes of the lanes a packed instruction works on, or None."""
    name = mnemonic.lower()
    name = name[1:] if name.startswith("v") else name
    if _REARRANGING.search(name):
        return None
    if name.endswith("ps"):
        return 4
    if name.endswith("pd"):
        return 8
    found = _PACKED_LANE.fullmatch(name)
    return _LANE[found[1]] if found else None


def _x86_element_bytes(body, position):
    """Width of one element moved by the packed load or store at body[position], or None."""
    ins = body[position]
    own = _lane_bytes(ins.mnemonic)
    name = ins.mnemonic.lower().lstrip("v")
    if own and not _BITWISE.match(name):
        return own  # the access is itself an arithmetic operation
    if not _BITWISE.match(name):
        return None
    order = body[position + 1:] + body[:position]  # one trip round the loop, starting after the access
    widths = set()
    if ins.is_load:
        live = set(ins.writes)
        for other in order:
            reads = live.intersection(other.data_reads)
            if reads and (width := _lane_bytes(other.mnemonic)):
                widths.add(width)
            if reads and _BITWISE.match(other.mnemonic.lower().lstrip("v")):
                live.update(other.writes)
            else:
                live.difference_update(other.writes)
    else:
        wanted = set(ins.data_reads) - set(ins.addr_regs)
        for other in reversed(order):
            written = wanted.intersection(other.writes)
            if not written:
                continue
            wanted -= written
            if width := _lane_bytes(other.mnemonic):
                widths.add(width)
            if _BITWISE.match(other.mnemonic.lower().lstrip("v")):
                wanted.update(other.data_reads)
    return widths.pop() if len(widths) == 1 else None


def _simd_lanes(loop):
    """Elements per iteration from how far each address moves and how wide its elements are.

    Every moving load and store must agree on the count.
    """
    body = loop.instructions
    _, advance = _register_advance(body)
    counts, coverage = set(), {}  # coverage: (base, index, scale, bytes moved) -> {offset: access bytes}
    for position, ins in enumerate(body):
        if not (ins.mem and (ins.is_load or ins.is_store)) or ins.mnemonic in ("lea", "nop"):
            continue
        base = advance(ins.mem.base) if ins.mem.base else 0
        index = advance(ins.mem.index) if ins.mem.index else 0
        if base is None or index is None:
            return None
        moved = base + index * ins.mem.scale
        if not moved:
            continue  # fixed address: a stack slot or constant
        width, access = _x86_element_bytes(body, position), (ins.mem.width or 0) // 8
        if not width or moved % width or not access or moved % access:
            return None
        counts.add(moved // width)
        coverage.setdefault((ins.mem.base, ins.mem.index, ins.mem.scale, moved), {})[ins.mem.disp % moved] = access
    # The accesses of one array together must reach every byte it advances: a vector load that
    # moves 48 bytes per iteration skips data, so 12 elements would be a guess.
    if any(sum(seen.values()) < key[3] for key, seen in coverage.items()):
        return None
    return counts.pop() if len(counts) == 1 else None


_GATHER = re.compile(r"vp?gather([dq])(d|q|ps|pd)")  # index width, data width
_DATA_BYTES = {"d": 4, "q": 8, "ps": 4, "pd": 8}


def _gather_lanes(loop):
    """Elements per iteration of a loop that reads its arrays with gathers (strided vector lanes).

    Each gather brings in different elements (the index registers are rebuilt between them), so the
    elements one array supplies per iteration are the lanes of all its gathers. Every array must
    agree. A loop that gathers the same array twice for one element (a stencil) is over-counted.
    """
    per_array = {}
    for ins in loop.instructions:
        found = _GATHER.fullmatch(ins.mnemonic.lower()) if ins.mem and ins.mem.index else None
        if not found:
            continue
        index_kind, data_bytes = found[1], _DATA_BYTES[found[2]]
        register = uops_db.register(ins.mem.index)
        destination = ins.operands[0]
        if not (register and destination.kind in uops_db.VECTOR_KINDS and destination.width):
            return None
        lanes = min(destination.width // 8 // data_bytes, register[2] // 8 // (4 if index_kind == "d" else 8))
        per_array[ins.mem.base] = per_array.get(ins.mem.base, 0) + lanes
    return next(iter(set(per_array.values()))) if len(set(per_array.values())) == 1 else None


def _down_counter(loop):
    """k for a loop closed by `jne` after `dec r` or `sub r, k` (or `add r, -k`), else None."""
    body = loop.instructions
    if not body or body[-1].mnemonic not in ("jne", "jnz"):
        return None
    for ins in reversed(body[:-1]):
        if ins.mnemonic not in ("dec", "sub", "add", "cmp", "test", "inc", "and", "or", "xor"):
            continue
        ops = ins.operands
        if ins.mnemonic == "dec" and len(ops) == 1:
            return 1
        if ins.mnemonic in ("sub", "add") and len(ops) == 2 and ops[0].reg and ops[1].kind == "IMM" and ops[1].value:
            k = ops[1].value if ins.mnemonic == "sub" else -ops[1].value
            return k if k > 0 else None
        return None
    return None


def _resolve_work(loop, remarks: str, lines):
    remark = mseries.pick_remark(mseries.remark_factors(remarks), lines)
    packed = _packed(loop)
    # Instructions come before remarks: a remark counts iterations of the source loop, which may
    # itself step by more than one element, and may describe another loop (a scalar tail, say).
    if stride := _induction_stride(loop):
        return stride, "compiler remarks" if remark == stride else "loop counter"
    if packed and (lanes := _simd_lanes(loop) or _gather_lanes(loop)):
        return lanes, "SIMD lanes"
    if remark:
        return remark, "compiler remarks"
    if not packed:
        counters = [i for i in loop.instructions if i.mnemonic in ("inc", "dec")
                    or (i.mnemonic in ("add", "sub") and len(i.operands) == 2 and i.operands[1].value == 1)]
        if len(counters) == 1:
            return 1, "loop counter"
        if step := _down_counter(loop):
            return step, "loop counter"
    raise mseries.WorkUnknown("no vectorizer remarks (hand-written SIMD or unusual loop shape)")


def resolve_work(loop, remarks: str, lines=None):
    """(array elements per hot-loop iteration, where the number came from, notes). Raises rather than guess."""
    work, source = _resolve_work(loop, remarks, lines)
    count = len(mseries.remark_factors(remarks))
    notes = [mseries.note("MULTIPLE_LOOPS", f"{count} loops were transformed; timed the hot loop, with elements "
                          f"per iteration from {source}")] if count > 1 else []
    return work, source, notes


def work_per_iteration(loop, remarks: str, lines=None):
    """(array elements per hot-loop iteration, where the number came from). Raises rather than guess."""
    return resolve_work(loop, remarks, lines)[:2]


def analyze_loop(loop, profile: dict, working_set_bytes: int = None, page_bytes: int = cache_sim.PAGE_4K,
                 dram_gbs: float = None, pattern: str = "sequential", arrays: dict = None):
    """(X86AnalyticalResult with memory and hazards applied, CacheReport or None, hazards).

    working_set_bytes: total array bytes; None means every access hits L1.
    arrays: {base register: address}, when the arrays' relative layout is known.
    """
    steady = facile_engine.analyze(loop, profile)
    unmodeled = [u for u in steady.unmodeled if not u.startswith(("Memory dependencies", "Cache and TLB"))]
    unmodeled.append("The pipeline tracer assumes L1 hits; memory costs are analytical only")
    unmodeled.append("Single core: no coherence traffic or fabric limits")
    streams, report, hazards = [], None, []
    try:
        streams = cache_sim.streams_from_loop(loop, working_set_bytes or LAYOUT_BYTES, arrays)
    except TraceUnknown as exc:
        if working_set_bytes:
            raise
        unmodeled.append(f"Load/store hazards not checked, addresses unknown: {exc}")
    if streams:
        hazards = lsu_hazards.loop_hazards(streams, profile) + lsu_hazards.advisories(loop, streams, profile)
        if not arrays and len({s.array for s in streams}) > 1:
            unmodeled.append("Relative layout of the arrays is unknown: aliasing between them is not checked")
    if working_set_bytes and streams:
        report = cache_sim.simulate(profile, streams, pattern, page_bytes)

    ghz = profile["clock"]["peak_ghz"]
    candidates = [(steady.binding_bottleneck, steady.cycles_per_iter)]
    forwarding = lsu_hazards.forwarding_bound(loop, hazards, profile)
    if forwarding <= steady.bounds["precedence"] + 1e-9:
        forwarding = 0.0  # the longest chain does not go through memory
    if forwarding:
        candidates.append(("store_forwarding", forwarding))
    beyond = {}
    if report:
        hierarchy = profile["memory"]["hierarchy"]
        beyond = {
            "l2_bandwidth": report.per_iteration("l2_bytes") / hierarchy["l2_bytes_per_cycle"],
            "slc_bandwidth": report.per_iteration("slc_bytes") / hierarchy["slc_bytes_per_cycle"],
            "dram_bandwidth": report.per_iteration("dram_bytes") / (roofline.dram_ceiling_gbs(profile, dram_gbs) / ghz),
            "memory_latency": report.per_iteration("demand_latency") / profile["x86_ext"]["l1d_miss_slots"],
        }
        candidates += list(beyond.items())
    cycles = max(value for _, value in candidates)
    binding = next(name for name, value in candidates if value >= cycles - 1e-3)
    stall = sum(h.cycles for h in hazards if h.kind == "alias_4k")
    if stall >= cycles:
        binding = "lsu_4k_alias"
    cycles += stall

    accessed = sum(s.access_bytes for s in streams)
    point = roofline.build(cycles, binding, roofline.flops_per_iteration(loop.instructions), accessed,
                           report.per_iteration("dram_bytes") if report else 0, profile, dram_gbs,
                           report.served_by if report else None)
    bounds = {**steady.bounds, **{name: round(value, 4) for name, value in beyond.items()},
              "in_core": steady.cycles_per_iter}
    if forwarding:
        bounds["store_forwarding"] = round(forwarding, 4)
    if stall:
        bounds["lsu_stall"] = stall
    result = dataclasses.replace(
        steady, cycles_per_iter=round(cycles, 4), binding_bottleneck=binding, bounds=bounds, roofline=point,
        ipc=round(steady.instructions / cycles, 3) if cycles else 0.0, unmodeled=unmodeled,
        port_utilization={k: round(v * steady.cycles_per_iter / cycles, 1) if cycles else 0.0
                          for k, v in steady.port_utilization.items()})
    return result, report, hazards


def _memory_warnings(source, profile, report, hazards) -> list:
    warnings = [h.message + (f". Fix: {h.fix}" if h.fix else "") for h in hazards if h.kind != "store_forward"]
    if report and report.tlb["warning"]:
        warnings.append(report.tlb["warning"])
    if profile["vendor"] == "Intel":  # the shared scan finds 64-byte padding; the reason differs from Apple's
        warnings += [w.split(" separates")[0] + " separates shared data by 64 bytes; Intel's L2 spatial prefetcher "
                     "works on 128-byte pairs" for w in coherence_warnings(source)]
    return warnings


_WARNING_KINDS = {"alias_4k", "stlf_fail", "fsfp_disabled", "split_lock", "split_line"}


def advisories(side: dict, profile: dict) -> list:
    """Everything worth telling the user about one evaluated kernel, as {kind, severity, message, fix, cycles}."""
    def note(kind, message, fix=None, cycles=0, severity=None):
        return {"kind": kind, "severity": severity or ("warning" if kind in _WARNING_KINDS else "info"),
                "message": message, "fix": fix, "cycles": cycles}

    out = [note(h["kind"], h["message"], h.get("fix") or None, h.get("cycles") or 0) for h in side["hazards"]]
    tlb = side["cache"] and side["cache"]["tlb"]["warning"]
    if tlb:
        out.append(note("tlb_reach", tlb, "back the arrays with 2 MiB huge pages", severity="warning"))
    if profile["vendor"] == "Intel":
        if side["unlaminated"]:
            count = len(side["unlaminated"])
            out.append(note("unlamination", f"unlamination: {count} instruction(s) with indexed addressing split into "
                            f"extra uops at rename (first: {side['unlaminated'][0]})",
                            "use base-only addressing: advance the pointer instead of indexing"))
        if profile["isa"]["simd_bits"] < 512:
            out.append(note("avx512_unavailable", f"{profile['core_name']} has no usable AVX-512: vectors are "
                            "limited to 256 bits"))
    return out


def _skipped_note(reason: str) -> dict:
    return {"kind": "memory_model_skipped", "severity": "warning", "cycles": 0, "fix": None,
            "message": f"The selected working set was NOT modelled: {reason}. These figures assume all data "
                       "is in L1 and are optimistic for larger data."}


def _with_fallback(evaluate, working_set_bytes):
    """(result, working set used, reason the memory model was skipped or None).

    Only for addresses that are computed without loaded data (a vector counter, say). Pointer
    chasing and indirect indexing still raise: an L1 estimate would be badly wrong for them.
    """
    try:
        return evaluate(working_set_bytes), working_set_bytes, None
    except cache_sim.AddressUnderivable as exc:
        return evaluate(None), None, str(exc)


def _evaluate(source, profile, work, iterations, require_work=True, **memory) -> dict:
    compiled = x86_compiler.compile_kernel(source, profile, extra_flags=mseries.ANALYSIS_FLAGS, syntax="intel")
    loop = asm_parser.hot_loop(asm_parser.parse(compiled.asm, profile), profile)
    if loop is None:
        raise ValueError("no loop found in the compiled kernel")
    notes = mseries.nested_notes(loop)
    if work is not None:
        source_of_work = "caller"
    else:
        try:
            work, source_of_work, found = resolve_work(loop, compiled.stderr,
                                                       mseries.hot_loop_lines(compiled.asm, loop))
        except mseries.WorkUnknown as exc:
            work, source_of_work, found = mseries.unknown_work(_packed(loop), exc, require_work)
        notes += found
    steady, report, hazards = analyze_loop(loop, profile, **memory)
    sim = uica_tracer.simulate(loop, profile, iterations=iterations)
    per_element = steady.cycles_per_iter / work if work else None
    in_core = steady.bounds["in_core"]
    unlaminated = [unit.instructions[0].text for unit in uops_db.build_units(loop.instructions, profile)
                   if unit.unlaminated]
    return {
        "unlaminated": unlaminated, "notes": notes,
        "elements_per_iter": work, "work_source": source_of_work, "analytical": steady, "sim": sim,
        "roofline": {**steady.roofline, "cycles_per_element": per_element},
        "binding": steady.binding_bottleneck, "cycles_per_element": per_element,
        "model_disagreement": abs(sim.cycles_per_iter - in_core) / in_core if in_core else 0.0,
        "warnings": compiled.warnings, "cache": report.to_dict() if report else None,
        "hazards": [h.to_dict() for h in hazards],
        "memory_warnings": _memory_warnings(source, profile, report, hazards),
    }


def simulate_kernel(source: str, profile_name: str, work: int = None, working_set_bytes: int = None,
                    clock_mode: str = "peak", iterations: int = None, max_events: int = 600,
                    page_bytes: int = cache_sim.PAGE_4K, dram_gbs: float = None,
                    pattern: str = "sequential") -> dict:
    """The keys of `compare.simulate_kernel`, plus `cache` and `hazards`. Runs nothing."""
    profile = profile_at(profile_name, clock_mode)
    side, _, skipped = _with_fallback(
        lambda size: _evaluate(source, profile, work, iterations, require_work=False, working_set_bytes=size,
                               page_bytes=page_bytes, dram_gbs=dram_gbs, pattern=pattern), working_set_bytes)
    notes = advisories(side, profile)
    if skipped:
        notes.insert(0, _skipped_note(skipped))
        side["memory_warnings"] = [notes[0]["message"], *side["memory_warnings"]]
    per_element = side["cycles_per_element"]
    return {
        "profile": profile["id"], "clock_mode": clock_mode, "clock_ghz": profile["clock"]["peak_ghz"],
        "elements_per_iter": side["elements_per_iter"],
        "cycles_per_element": None if per_element is None else round(per_element, 4),
        "cyclone_cycles_per_element": None,
        "roofline": side["roofline"], "cache": side["cache"], "hazards": side["hazards"], "advisories": notes,
        "memory_warnings": side["memory_warnings"], "warnings": side["warnings"],
        "approximations": [{**each, "side": "both"} for each in side["notes"]],
        **mseries.pipeline_view(side, profile, max_events),
    }


def compare(original_cpp: str, optimized_cpp: str, profile_name: str, work_per_iter=None,
            iterations: int = None, working_set_bytes: int = None, clock_mode: str = "peak",
            page_bytes: int = cache_sim.PAGE_4K, dram_gbs: float = None, pattern: str = "sequential") -> dict:
    """Original against optimized, in the shape `compare.compare` returns."""
    profile = profile_at(profile_name, clock_mode)
    works = work_per_iter or (None, None)
    memory = dict(page_bytes=page_bytes, dram_gbs=dram_gbs, pattern=pattern)

    def both(size):  # the two kernels must be compared under the same memory assumption
        return (_evaluate(original_cpp, profile, works[0], iterations, working_set_bytes=size, **memory),
                _evaluate(optimized_cpp, profile, works[1], iterations, working_set_bytes=size, **memory))

    (before, after), working_set_bytes, skipped = _with_fallback(both, working_set_bytes)
    notes = {}
    for side_name, side in (("before", before), ("after", after)):
        for each in advisories(side, profile):
            key = (each["kind"], each["message"])
            notes[key] = {**each, "side": "both" if key in notes else side_name}
    notes = list(notes.values())
    if skipped:
        notes.insert(0, {**_skipped_note(skipped), "side": "both"})
    speedup = before["cycles_per_element"] / after["cycles_per_element"]
    band, band_source = mseries.speedup_band(None)
    where = (f"{working_set_bytes} byte working set with synthesized addresses" if working_set_bytes
             else "all data in L1")
    card = {
        "functional_status": "not_run",
        "predicted_speedup_range": [mseries._significant(speedup * (1 - band), up=False),
                                    mseries._significant(speedup * (1 + band), up=True)],
        "speedup_band_pct": round(100 * band), "speedup_band_source": band_source,
        "directional_confidence": mseries.confidence(
            speedup, band, "assumed" in (before["work_source"], after["work_source"])),
        "bottleneck_before": before["binding"], "bottleneck_after": after["binding"],
        "calibration_note": f"Steady-state model of {profile['core_name']}, {where}. Speedup range is +/-{band:.0%} "
                            f"({band_source}). Not measured on hardware. Kernels were not executed.",
        "work_per_iter": {"original": before["elements_per_iter"], "optimized": after["elements_per_iter"],
                          "source": [before["work_source"], after["work_source"]]},
        "cyclone_comparison": None,
        "model_agreement": {"original_pct_diff": round(100 * before["model_disagreement"], 2),
                            "optimized_pct_diff": round(100 * after["model_disagreement"], 2)},
        "memory_warnings": ([notes[0]["message"]] if skipped else [])
        + sorted(set(before["memory_warnings"] + after["memory_warnings"])),
        "roofline": {"before": before["roofline"], "after": after["roofline"]},
        "calibration": None,
    }

    def summary(side):
        return {"elements_per_iter": side["elements_per_iter"],
                "cycles_per_element": round(side["cycles_per_element"], 4),
                "analytical": side["analytical"].to_dict(), "roofline": side["roofline"],
                "sim_cycles_per_iter": side["sim"].cycles_per_iter,
                "cache": side["cache"], "hazards": side["hazards"]}

    return {
        "profile": profile["id"], "speedup": round(speedup, 3), "verification_card": card,
        "original": summary(before), "optimized": summary(after), "trace": after["sim"].trace(card),
        "advisories": notes,
        "approximations": mseries.merge_notes(before["notes"], after["notes"]),
        "warnings": sorted(set(before["warnings"] + after["warnings"])),
        "pipelines": {"before": mseries.pipeline_view(before, profile),
                      "after": mseries.pipeline_view(after, profile)},
    }
