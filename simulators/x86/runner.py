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


def _induction_stride(loop):
    """Elements per iteration read from the loop's element counter, or None.

    The counter is a register stepped by a constant that indexes memory or is tested to leave the loop.

    The counter may count vectors or bytes rather than elements, so every advancing address must
    move by a whole number of bytes per counted step; with SIMD, by less than one 16 byte register.
    """
    body = loop.instructions
    wide = {}  # any register name -> its 64-bit parent
    for ins in body:
        for name in [o.reg for o in ins.operands if o.reg] + ([ins.mem.base, ins.mem.index] if ins.mem else []):
            if name and (found := uops_db.register(name)):
                wide[name] = found[0]

    def advance(name):
        """Constant change of a register per iteration; None if it changes any other way."""
        reg = wide.get(name, name)
        writes = [i for i in body if i.operands and i.operands[0].reg and wide[i.operands[0].reg] == reg
                  and i.mnemonic not in ("cmp", "test")]
        if not writes:
            return 0
        return _constant_step(writes[0]) if len(writes) == 1 else None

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
    vector = any(o.kind in uops_db.VECTOR_KINDS for i in body for o in i.operands)
    if step < 2 or not moves:
        return None
    if any(moved % step or (vector and moved // step >= 16) for moved in moves):
        return None
    if max(widths) > 1 and all(moved == step for moved in moves):
        return None  # the counter is a byte offset
    return step


def work_per_iteration(loop, remarks: str):
    """(array elements per hot-loop iteration, where the number came from). Raises rather than guess."""
    factors = {}
    for line, column, message in mseries._REMARK.findall(remarks):
        if not re.search(r"interleaved count|unrolled loop by a factor", message):
            continue
        entry = factors.setdefault((line, column), {})
        if m := re.search(r"width: (\d+), interleaved count: (\d+)", message):
            entry["vector"] = max(entry.get("vector", 0), int(m[1]) * int(m[2]))
        elif m := re.search(r"interleaved loop \(interleaved count: (\d+)", message):
            entry["vector"] = max(entry.get("vector", 0), int(m[1]))
        elif m := re.search(r"unrolled loop by a factor of (\d+)", message):
            entry["unroll"] = int(m[1])
    stride = _induction_stride(loop)
    works = [entry.get("vector", 1) * entry.get("unroll", 1) for entry in factors.values()]
    # A remark may describe another loop (a scalar tail, say); the hot loop's own counter cannot.
    if stride and works != [stride]:
        return stride, "loop counter"
    if len(works) > 1:
        raise mseries.WorkUnknown("several loops were transformed; cannot tell which one is hot")
    if works:
        return works[0], "compiler remarks"
    packed = any(any(o.kind in uops_db.VECTOR_KINDS for o in i.operands) and re.match(r"v?p|.*p[sd]$", i.mnemonic)
                 for i in loop.instructions)
    counters = [i for i in loop.instructions if i.mnemonic in ("inc", "dec")
                or (i.mnemonic in ("add", "sub") and len(i.operands) == 2 and i.operands[1].value == 1)]
    if not packed and len(counters) == 1:
        return 1, "loop counter"
    raise mseries.WorkUnknown("no vectorizer remarks (hand-written SIMD or unusual loop shape)")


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
    compiled = x86_compiler.compile_kernel(source, profile, extra_flags=mseries.REMARK_FLAGS, syntax="intel")
    loop = asm_parser.hot_loop(asm_parser.parse(compiled.asm, profile), profile)
    if loop is None:
        raise ValueError("no loop found in the compiled kernel")
    if work is not None:
        source_of_work = "caller"
    else:
        try:
            work, source_of_work = work_per_iteration(loop, compiled.stderr)
        except mseries.WorkUnknown:
            if require_work:
                raise
            source_of_work = "unknown"
    steady, report, hazards = analyze_loop(loop, profile, **memory)
    sim = uica_tracer.simulate(loop, profile, iterations=iterations)
    per_element = steady.cycles_per_iter / work if work else None
    in_core = steady.bounds["in_core"]
    unlaminated = [unit.instructions[0].text for unit in uops_db.build_units(loop.instructions, profile)
                   if unit.unlaminated]
    return {
        "unlaminated": unlaminated,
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
        "directional_confidence": mseries.confidence(speedup, band),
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
        "warnings": sorted(set(before["warnings"] + after["warnings"])),
        "pipelines": {"before": mseries.pipeline_view(before, profile),
                      "after": mseries.pipeline_view(after, profile)},
    }
