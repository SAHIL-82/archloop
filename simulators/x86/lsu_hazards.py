"""x86 load/store hazards: 4K aliasing, store forwarding, split lines, atomics.

Costs are published or estimated figures from the profile, not measurements. Forwarding
latencies feed the dependency graph (`forwarding_bound`), so they limit throughput only when a
store really feeds a later load around a loop; 4K aliasing is charged as a stall.
"""
from dataclasses import asdict, dataclass

from simulators.x86 import facile_engine, uops_db

ALIAS_CYCLES = 5
WINDOW = 4  # earlier iterations whose stores may still be in the store buffer
LINE = 64


@dataclass(frozen=True)
class Access:
    address: int
    size: int
    is_store: bool
    mode: str = "base_only"
    text: str = ""


@dataclass(frozen=True)
class Hazard:
    kind: str  # alias_4k | store_forward | fsfp_disabled | stlf_fail | split_line | lock | split_lock | ...
    message: str
    cycles: float = 0  # stall for alias_4k; forwarding latency for the store-forward kinds
    fix: str = ""
    store: int = None  # instruction positions in the loop
    load: int = None
    distance: int = 0  # iterations between the store and the load

    def to_dict(self) -> dict:
        return asdict(self)


def _crosses_line(access) -> bool:
    return access.address % LINE + access.size > LINE


def _forwarding(store, load, profile) -> Hazard:
    rules = profile["x86_ext"]["store_forwarding"]
    if store.address <= load.address and load.address + load.size <= store.address + store.size:
        kind, cycles, fix = "store_forward", rules["cycles"], ""
        if "fast_cycles" in rules:  # Raptor Cove's Fast Store Forwarding Predictor
            if {store.mode, load.mode} & {"sib_indexed", "rip_relative"}:
                kind, cycles = "fsfp_disabled", rules["sib_disabled_cycles"]
                fix = "use base or base+displacement addressing on both sides to re-enable FSFP"
            else:
                cycles = rules["fast_cycles"]
        message = f"{kind}: {load.size}-byte load forwarded from a {store.size}-byte store, ~{cycles} cycles"
        if _crosses_line(load) or _crosses_line(store):
            cycles += rules["cross_line_extra"]
            message += f"; crosses a 64-byte line (+{rules['cross_line_extra']})"
            fix = fix or "align the data so it stays within one cache line"
        return Hazard(kind, message, cycles, fix)
    return Hazard("stlf_fail", f"stlf_fail: a {load.size}-byte load is only partly covered by a {store.size}-byte "
                  f"store; it waits ~{rules['fail_cycles']} cycles for the store to commit", rules["fail_cycles"],
                  "load with the same width and offset as the store, or merge the values in registers")


def classify(store: Access, load: Access, profile: dict):
    """The hazard between an earlier store and a later load, or None."""
    if store.address < load.address + load.size and load.address < store.address + store.size:
        return _forwarding(store, load, profile)
    apart = (load.address - store.address) % 4096
    if store.address >> 12 != load.address >> 12 and (apart < store.size or 4096 - apart < load.size):
        return Hazard("alias_4k", f"alias_4k: load at ...{load.address & 0xFFF:03x} matches the low 12 bits of a "
                      f"store to another page, ~{ALIAS_CYCLES} cycle replay", ALIAS_CYCLES,
                      "offset one array by +64B so the low address bits differ")
    return None


def detect(accesses: list, profile: dict) -> list:
    """Hazards in one straight-line sequence of accesses, in program order."""
    hazards, stores = [], []
    for access in accesses:
        if access.is_store:
            stores.append(access)
            continue
        found = [h for h in (classify(s, access, profile) for s in reversed(stores)) if h]
        forwarded = [h for h in found if h.kind != "alias_4k"]
        if found:
            hazards.append((forwarded or found)[0])  # the youngest overlapping store decides
    return hazards


def loop_hazards(streams: list, profile: dict) -> list:
    """Store-to-load hazards of one steady-state iteration."""
    hazards = []
    for load in (s for s in streams if not s.is_store):
        here = Access(load.address(WINDOW), load.access_bytes, False, load.mode, load.text)
        forward, alias = None, None
        for distance in range(WINDOW + 1):  # youngest store first
            for store in reversed([s for s in streams if s.is_store]):
                if distance == 0 and store.index >= load.index:
                    continue  # a later instruction, or this instruction's own write-back
                if store.array != load.array and not (store.known and load.known):
                    continue
                found = classify(Access(store.address(WINDOW - distance), store.access_bytes, True, store.mode,
                                        store.text), here, profile)
                if not found:
                    continue
                found = Hazard(found.kind, f"{found.message} ({store.text} -> {load.text})", found.cycles, found.fix,
                               store.index, load.index, distance)
                if found.kind == "alias_4k":
                    alias = alias or found
                else:
                    forward = found
                    break
            if forward:
                break
        if forward or alias:
            hazards.append(forward or alias)
    return hazards


def advisories(loop, streams: list, profile: dict) -> list:
    """Hazards that need no store/load pair."""
    out = []
    intel = profile["vendor"] == "Intel"
    for stream in streams:
        split = any(_crosses_line(Access(stream.address(k), stream.access_bytes, stream.is_store))
                    for k in range(8))
        if stream.atomic:
            if split:
                out.append(Hazard("split_lock", f"split_lock: atomic spans two cache lines and locks the memory bus "
                                  f"({stream.text})", fix="align the atomic to its own size", load=stream.index))
            elif not stream.is_store:
                out.append(Hazard("lock", f"lock: atomic read-modify-write serializes the store buffer ({stream.text})",
                                  fix="accumulate locally and publish once", load=stream.index))
        elif split:
            out.append(Hazard("split_line", f"split_line: access crosses a 64-byte line ({stream.text})",
                              fix="align the array to 64 bytes", load=stream.index))
    if intel and any(s.atomic for s in streams):
        out.append(Hazard("adjacent_line", "adjacent_line: Intel's L2 spatial prefetcher pulls 128-byte pairs, so "
                          "contended atomics 64 bytes apart can still false-share", fix="pad to 128 bytes"))
    if profile["id"] == "intel_skylake" and any("zmm" in i.text for i in loop.instructions):
        out.append(Hazard("avx512_license", "avx512_license: client Skylake has no AVX-512; on Skylake-X, heavy "
                          "512-bit work lowers the core clock (licence L2)", fix="try 256-bit vectors"))
    return list(dict.fromkeys(out))


def forwarding_bound(loop, hazards: list, profile: dict) -> float:
    """Cycles per iteration of the longest chain once store->load forwarding is part of it."""
    pairs = [h for h in hazards if h.kind in ("store_forward", "fsfp_disabled", "stlf_fail")]
    if not pairs:
        return 0.0
    units = uops_db.build_units(loop.instructions, profile)
    unit_of, position = {}, 0
    for unit in units:
        for _ in unit.instructions:
            unit_of[position] = unit
            position += 1
    nodes, edges = facile_engine.dependency_graph(units)
    number = {node: k for k, node in enumerate(nodes)}
    memory = {h.store: len(nodes) + k for k, h in enumerate({h.store: h for h in pairs}.values())}

    def work(unit):
        return max(unit.latency.values(), default=0) if any(u.kind == "compute" for u in unit.uops) else 0

    last = {reg: u.index for u in units for reg in u.writes}
    for store_at, node in memory.items():  # what the stored value depends on
        unit = unit_of[store_at]
        for source in unit.data_reads:
            earlier = [u.index for u in units[:unit.index] if source in u.writes]
            producer = earlier[-1] if earlier else last.get(source)
            if producer is not None:
                edges.append((number[(producer, source)], node, work(unit), 0 if earlier else 1))
    for hazard in pairs:
        unit = unit_of[hazard.load]
        cycles = hazard.cycles + work(unit)
        for target in unit.writes:
            edges.append((memory[hazard.store], number[(unit.index, target)], cycles, hazard.distance))
        if hazard.load in memory:  # read-modify-write: the value loaded is the value stored again
            edges.append((memory[hazard.store], memory[hazard.load], cycles, hazard.distance))
    ratio, _ = facile_engine.max_cycle_ratio(len(nodes) + len(memory), edges)
    return float(ratio)
