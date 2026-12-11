"""Public `simulate_kernel` and `compare` for Oryon, in the shape of `engine.compare` and `x86.runner`.

Cycles come from the Oryon cycle simulator (through `oryon.engine`), not the Apple analytical bound.
Not validated against hardware. Runs nothing.
"""
from simulators.engine import compare as mseries
from simulators.oryon import diagnostics, engine, regimes
from simulators.profiles import loader

_MODES = {"peak": "boost_1c", "sustained": "sustained_ultrabook"}  # the shared two-value clock names


def _settings(profile_name: str, clock_mode: str, abi: str):
    clock_mode = _MODES.get(clock_mode, clock_mode)
    return regimes.configure(loader.get_profile(profile_name), clock_mode, abi), clock_mode


def _side(source, profile, clock_mode, work, working_set_bytes, require_work=True, **options) -> dict:
    result = engine.evaluate(source, working_set_bytes=working_set_bytes, clock_mode=clock_mode, **options)
    if result["status"] != "ok":
        raise ValueError(result["reason"])
    notes = mseries.nested_notes(result["loop"])
    if work is not None:
        source_of_work = "caller"
    else:
        try:
            work, source_of_work, found = mseries.resolve_work(result["loop"], result["remarks"], result["lines"])
        except mseries.WorkUnknown as exc:
            simd = any(i.arrangement for i in result["loop"].instructions)
            work, source_of_work, found = mseries.unknown_work(simd, exc, require_work)
        notes += found
    sim = result["sim"]
    per_element = sim.cycles_per_iter / work if work else None
    point = {**result["roofline"], "cycles_per_element": per_element}
    return {
        "result": result, "elements_per_iter": work, "work_source": source_of_work, "sim": sim, "notes": notes,
        "roofline": point, "binding": point["binding"], "cycles_per_element": per_element,
        "hazards": diagnostics.badges(result, profile, working_set_bytes),
        "regime": diagnostics.regime(result, profile, clock_mode, working_set_bytes),
    }


def pipeline_view(side: dict, profile: dict, max_events: int = 600) -> dict:
    """The keys of `compare.pipeline_view`; port pressure is the simulator's busy share."""
    sim, result = side["sim"], side["result"]
    return {
        "cycles_per_iter": sim.cycles_per_iter,
        "sim_cycles_per_iter": sim.cycles_per_iter,
        "ipc": sim.ipc,
        "instructions": len(result["loop"].instructions),
        "bottleneck": side["binding"],
        "bounds": side["roofline"]["bounds"],
        "critical_chain": [],
        "ports": [{"id": p["id"], "kind": p["kind"],
                   "pressure_pct": round(min(100.0, 100 * sim.port_busy[p["id"]] / sim.cycles), 1)}
                  for p in profile["ports"]],
        "stalls": sim.stalls,
        "unmodeled": sim.unmodeled,
        "timeline": mseries.timeline_view(sim, max_events),
    }


def structures(side: dict, profile: dict) -> dict:
    """Capacity and highest occupancy of the ROB, reservation stations and load/store queues."""
    peak, ooo = side["result"]["peak_occupancy"], profile["ooo"]
    return {
        "rob": {"entries": ooo["rob_entries"], "peak": side["sim"].max_inflight},
        "reservation_stations": [
            {"name": pool["name"], "entries": pool["entries_per_pipe"] * len(pool["pipes"]),
             "peak": peak.get(pool["name"], 0)}
            for pool in profile["oryon_ext"]["backend"]["pools"]],
        "ldq": {"entries": ooo["load_queue"], "peak": peak.get("ldq", 0)},
        "stq": {"entries": ooo["store_queue"], "peak": peak.get("stq", 0)},
    }


def _advisory(badge: dict, side: str = None) -> dict:
    note = {"kind": badge["code"], **{k: badge[k] for k in ("severity", "message", "fix", "cycles")}}
    return {**note, "side": side} if side else note


def _merged(sides: dict) -> list:
    """One entry per badge across both kernels, marked with where it appears."""
    out = {}
    for name, side in sides.items():
        for badge in side["hazards"]:
            key = (badge["code"], badge["message"])
            out[key] = {**badge, "side": "both" if key in out else name}
    return list(out.values())


def _block(sides: dict, profile: dict, clock_mode: str, abi: str, page_size_kib: int, layout) -> dict:
    first = next(iter(sides.values()))["result"]
    budget = diagnostics.error_budget([s["regime"] for s in sides.values()], profile)
    disclosures = {d["code"]: d for s in sides.values() for d in s["result"]["disclosures"]}
    coherence = [w for s in sides.values() for w in s["result"]["coherence_warnings"]]
    return {
        "label": first["label"], "clock_mode": clock_mode, "clock_ghz": first["clock_ghz"], "abi": abi,
        "page_size_kib": page_size_kib, "layout": layout,
        "regime": budget["regime"], "error_budget": budget,
        "calibration_disclosure": profile["oryon_ext"]["calibration_disclosure"],
        "disclosures": list(disclosures.values()),
        "structures": {name: structures(side, profile) for name, side in sides.items()},
        "abi_report": {name: side["result"]["abi_report"] for name, side in sides.items()}
        if abi == "arm64ec" else None,
        "ns_per_iter": {name: side["result"]["ns_per_iter"] for name, side in sides.items()},
        "coherence": coherence[0] if coherence else None,
    }


def _warnings(sides) -> list:
    return sorted({w for side in sides for w in side["result"]["compiler_warnings"]})


def simulate_kernel(source: str, profile_name: str, work: int = None, working_set_bytes: int = None,
                    clock_mode: str = "peak", max_events: int = 600, abi: str = "classic_arm64",
                    large_pages: bool = False, layout="staggered") -> dict:
    """The keys of `compare.simulate_kernel`, plus `hazards`, `advisories` and `oryon`."""
    profile, clock_mode = _settings(profile_name, clock_mode, abi)
    side, _, skipped = mseries.with_memory_fallback(
        lambda size: _side(source, profile, clock_mode, work, size, require_work=False, abi=abi,
                           large_pages=large_pages, layout=layout), working_set_bytes)
    per_element = side["cycles_per_element"]
    block = _block({"kernel": side}, profile, clock_mode, abi, side["result"]["page_size_kib"], layout)
    return {
        "profile": profile["id"], "clock_mode": clock_mode, "clock_ghz": profile["clock"]["peak_ghz"],
        "elements_per_iter": side["elements_per_iter"],
        "cycles_per_element": None if per_element is None else round(per_element, 4),
        "cyclone_cycles_per_element": None,
        "roofline": side["roofline"], "hazards": side["hazards"],
        "advisories": [_advisory(b) for b in side["hazards"]],
        "memory_warnings": [b["title"] for b in side["hazards"] if b["severity"] == "warning"],
        "warnings": _warnings([side]), "oryon": block,
        "approximations": [{**each, "side": "both"}
                        for each in side["notes"] + ([mseries.skipped_note(skipped)] if skipped else [])],
        **pipeline_view(side, profile, max_events),
    }


def compare(original_cpp: str, optimized_cpp: str, profile_name: str, work_per_iter=None,
            working_set_bytes: int = None, clock_mode: str = "peak", abi: str = "classic_arm64",
            large_pages: bool = False, layout="staggered") -> dict:
    """Original against optimized, in the shape `compare.compare` returns."""
    profile, clock_mode = _settings(profile_name, clock_mode, abi)
    works = work_per_iter or (None, None)
    options = dict(abi=abi, large_pages=large_pages, layout=layout)

    def both(size):  # the two kernels must be compared under the same memory assumption
        return (_side(original_cpp, profile, clock_mode, works[0], size, **options),
                _side(optimized_cpp, profile, clock_mode, works[1], size, **options))

    (before, after), working_set_bytes, skipped = mseries.with_memory_fallback(both, working_set_bytes)
    model_notes = mseries.merge_notes(before["notes"], after["notes"])
    if skipped:
        model_notes.insert(0, {**mseries.skipped_note(skipped), "side": "both"})
    sides = {"before": before, "after": after}
    block = _block(sides, profile, clock_mode, abi, after["result"]["page_size_kib"], layout)

    speedup = before["cycles_per_element"] / after["cycles_per_element"]
    budget = block["error_budget"]
    band = budget["error_pct"][1] / 100
    band_source = f"upper edge of the estimated error band for {budget['label']}"
    notes = _merged(sides)
    block["hazards"] = notes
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
        "calibration_note": f"Model estimate of {profile['core_name']} at {profile['clock']['peak_ghz']} GHz, "
                            f"{where}. Speedup range is +/-{band:.0%} ({band_source}). Not validated on hardware. "
                            "Kernels were not executed.",
        "work_per_iter": {"original": before["elements_per_iter"], "optimized": after["elements_per_iter"],
                          "source": [before["work_source"], after["work_source"]]},
        "cyclone_comparison": None,
        "model_agreement": None,
        "memory_warnings": sorted({b["title"] for b in notes if b["severity"] == "warning"}),
        "roofline": {"before": before["roofline"], "after": after["roofline"]},
        "calibration": None,
    }

    def summary(side):
        sim = side["sim"]
        return {"elements_per_iter": side["elements_per_iter"],
                "cycles_per_element": round(side["cycles_per_element"], 4),
                "analytical": {"cycles_per_iter": sim.cycles_per_iter, "binding_bottleneck": side["binding"],
                               "bounds": side["roofline"]["bounds"]},
                "roofline": side["roofline"], "sim_cycles_per_iter": sim.cycles_per_iter,
                "hazards": side["hazards"]}

    return {
        "profile": profile["id"], "speedup": round(speedup, 3), "verification_card": card,
        "original": summary(before), "optimized": summary(after), "trace": after["sim"].trace(card),
        "advisories": [_advisory(b, b["side"]) for b in notes], "oryon": block, "approximations": model_notes,
        "warnings": _warnings([before, after]),
        "pipelines": {name: pipeline_view(side, profile) for name, side in sides.items()},
    }
