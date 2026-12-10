"""Facile-style analytical throughput of one x86-64 block: independent lower bounds, take the max.

    Intel loop (DSB):       T_PL = max(DSB, Issue, Ports, Precedence)
    Intel unrolled:         T_PU = max(Predec, Dec, Issue, Ports, Precedence)
    AMD loop (op cache):    T_PL = max(OpCache, Issue, Ports, Precedence)
    AMD unrolled:           T_PU = max(Dec, Issue, Ports, Precedence)

Ties are broken in the order listed. Returns the M-series `AnalyticalResult` plus x86 fields.
Loops are assumed to run from the uop cache: no loop stream detector or loop buffer is modelled.
"""
import math
from dataclasses import dataclass, field
from fractions import Fraction

from simulators.engine import analytical
from simulators.x86 import uops_db

SUPPORTED = ("intel_skylake", "intel_raptor_cove", "amd_zen4", "amd_zen5")

UNMODELED = [
    "Memory dependencies and store forwarding",
    "Cache and TLB misses: every access hits L1",
    "Branch mispredicts",
    "Load and store queue capacity",
]
_JCC_ERRATUM = "The Skylake JCC-erratum microcode (jumps touching a 32-byte boundary leave the DSB)"
_AMD_PORTS = "AMD integer, AGU and store pipe bindings are estimates: uops.info measures only the FP pipes"

# Facile's component names and the labels ArchLoop already shows.
_LABELS = {"Predec": "predecode", "Dec": "decode", "DSB": "dsb", "OpCache": "op_cache", "Issue": "dispatch",
           "Precedence": "dependency_chain"}


@dataclass
class X86AnalyticalResult(analytical.AnalyticalResult):
    t_loop: float = None  # None for straight-line code
    t_unrolled: float = 0.0
    mode: str = "loop"  # which of the two cycles_per_iter is
    facile_bottleneck: str = ""
    bounds_loop: dict = field(default_factory=dict)
    bounds_unrolled: dict = field(default_factory=dict)


def require_x86(profile: dict) -> None:
    if profile["id"] not in SUPPORTED:
        raise uops_db.UnmodeledInstruction(f"the x86 engine models {', '.join(SUPPORTED)} only, not {profile['id']}")


# ---- front end ---------------------------------------------------------------

_PREFIX_BYTES = frozenset([0x26, 0x2E, 0x36, 0x3E, 0x64, 0x65, 0x66, 0x67, 0xF0, 0xF2, 0xF3, *range(0x40, 0x50)])
_VECTOR_PREFIXES = {0xC5: 2, 0xC4: 3, 0x62: 4}  # VEX2, VEX3, EVEX: total prefix length


def opcode_offset(encoding: bytes) -> int:
    """Index of the nominal opcode: the first byte after legacy, REX, VEX or EVEX prefixes."""
    position = 0
    while position < len(encoding) - 1 and encoding[position] in _PREFIX_BYTES:
        position += 1
    return position + _VECTOR_PREFIXES.get(encoding[position], 0)


def predecode_bound(instructions, width: int = 5, block: int = 16) -> float:
    """`block`-byte fetch blocks, `width` predecode slots a cycle, +3 cycles per LCP.

    An instruction takes a slot in the block holding its last byte. As in Facile, one whose
    opcode starts in an earlier block takes a second slot there.
    """
    length = sum(i.length for i in instructions)
    copies = math.lcm(length, block) // length
    slots, penalty, offset = {}, 0, 0
    for _ in range(copies):
        for instruction in instructions:
            opcode = (offset + opcode_offset(instruction.encoding)) // block
            last = (offset + instruction.length - 1) // block
            slots[last] = slots.get(last, 0) + 1
            if opcode != last:
                slots[opcode] = slots.get(opcode, 0) + 1
            penalty += 3 * instruction.lcp
            offset += instruction.length
    return (sum(math.ceil(count / width) for count in slots.values()) + penalty) / copies


def decode_groups(units, position: int, simple: int, taken_branch_ends_group: bool):
    """Units decoded in one cycle starting at `position`: (count, extra microcode cycles)."""
    count, extra = 0, 0
    while position + count < len(units):
        unit = units[position + count]
        if count and (unit.needs_complex or count > simple):
            break
        count += 1
        if unit.uops_ms:
            extra = math.ceil(unit.uops_ms / 4)
            break
        if unit.is_branch and taken_branch_ends_group and position + count == len(units):
            break
    return count, extra


def decode_bound(units, simple: int = 4, loop: bool = False) -> float:
    """One complex plus `simple` simple decoders over back-to-back copies, in steady state."""
    stream = units * 2
    seen, position, cycles, iterations = {}, 0, 0, 0
    while position not in seen:
        seen[position] = (cycles, iterations)
        # A group may continue into the next copy unless a taken branch ends it.
        window = units if loop else stream
        count, extra = decode_groups(window, position, simple, loop)
        cycles += 1 + extra
        position += count
        while position >= len(units):
            position -= len(units)
            iterations += 1
    before_cycles, before_iterations = seen[position]
    return (cycles - before_cycles) / (iterations - before_iterations)


def dsb_windows(units, window_bytes: int = 32) -> dict:
    """Code window -> (fused uops, branches), by each unit's first instruction."""
    windows = {}
    for unit in units:
        key = unit.instructions[0].offset // window_bytes
        uops, branches = windows.get(key, (0, 0))
        windows[key] = (uops + unit.decoded_uops, branches + unit.is_branch)
    return windows


def dsb_bound(units, profile):
    """(cycles per iteration from the uop cache, whether the block fits it at all)."""
    cache = profile["x86_ext"]["uop_cache"]
    width, ports = cache["width"], cache["read_ports"] or 1
    windows = dsb_windows(units, cache["window_bytes"]).values()
    fits = sum(u for u, _ in windows) <= cache["entries"]
    if "line_uops" in cache:  # line geometry is only known for Skylake
        fits = fits and all(
            max(math.ceil(uops / cache["line_uops"]), math.ceil(branches / cache["max_branches_per_line"]))
            <= cache["ways_per_32b"] for uops, branches in windows)
    cycles = sum(math.ceil(uops / (width // ports)) for uops, _ in windows) / ports
    return float(cycles), fits


def amd_decode_bound(instructions, units, profile) -> float:
    """Fetch bytes and decoder count per cycle; microcoded instructions stall for their extra ops."""
    fetch = sum(i.length for i in instructions) / profile["x86_ext"]["l1i_fetch_bytes_per_cycle"]
    decode = len(instructions) / profile["frontend"]["decode_width"]
    microcode = sum(math.ceil(u.uops_ms / 4) for u in units)
    return max(fetch, decode + microcode)


# ---- precedence --------------------------------------------------------------

def dependency_graph(units):
    """Nodes are (unit, register written); edges are (producer, consumer, cycles, iterations apart)."""
    nodes = [(u.index, reg) for u in units for reg in u.writes]
    number = {node: k for k, node in enumerate(nodes)}
    last = {reg: u.index for u in units for reg in u.writes}  # producer left from the previous iteration
    current, edges = {}, []
    for unit in units:
        for source, target, cycles in unit.edges:
            producer = current.get(source, last.get(source))
            if producer is None:  # loop invariant
                continue
            distance = 0 if source in current else 1
            edges.append((number[(producer, source)], number[(unit.index, target)], cycles, distance))
        for reg in unit.writes:
            current[reg] = unit.index
    return nodes, edges


def max_cycle_ratio(count: int, edges):
    """Howard's policy iteration for max sum(cycles) / sum(distance) over cycles, exactly.

    Returns (Fraction, node list of one critical cycle), or (0, []) for an acyclic graph.
    Every cycle must have a positive total distance.
    """
    successors = {n: [] for n in range(count)}
    for producer, consumer, cycles, distance in edges:
        successors[producer].append((consumer, cycles, distance))
    while True:  # drop nodes that cannot reach a cycle
        dead = {n for n, out in successors.items() if not out}
        if not dead:
            break
        successors = {n: [e for e in out if e[0] not in dead] for n, out in successors.items() if n not in dead}
    if not successors:
        return Fraction(0), []

    policy = {n: max(out, key=lambda e: e[1]) for n, out in successors.items()}
    while True:
        ratio, value, cycle_of = {}, {}, {}
        for start in successors:
            path, index, node = [], {}, start
            while node not in ratio and node not in index:
                index[node] = len(path)
                path.append(node)
                node = policy[node][0]
            if node in index:  # a new cycle of the policy graph
                cycle = path[index[node]:]
                eta = Fraction(sum(Fraction(policy[n][1]) for n in cycle), sum(policy[n][2] for n in cycle))
                ratio[node], value[node], cycle_of[node] = eta, Fraction(0), cycle
                for member in reversed(cycle[1:]):
                    following, cycles, distance = policy[member]
                    ratio[member], cycle_of[member] = eta, cycle
                    value[member] = cycles - eta * distance + value[following]
                path = path[:index[node]]
            for member in reversed(path):
                following, cycles, distance = policy[member]
                ratio[member], cycle_of[member] = ratio[following], cycle_of[following]
                value[member] = cycles - ratio[member] * distance + value[following]

        changed = False
        for node, out in successors.items():
            best = max(out, key=lambda e: ratio[e[0]])
            if ratio[best[0]] > ratio[node]:
                policy[node], changed = best, True
        if not changed:
            for node, out in successors.items():
                gains = [(e[1] - ratio[node] * e[2] + value[e[0]], e) for e in out if ratio[e[0]] == ratio[node]]
                gain, best = max(gains, key=lambda g: g[0])
                if gain > value[node]:
                    policy[node], changed = best, True
        if not changed:
            top = max(successors, key=lambda n: ratio[n])
            return ratio[top], cycle_of[top]


def precedence_bound(units):
    """(Fraction of cycles per iteration, instruction texts on the critical chain)."""
    nodes, edges = dependency_graph(units)
    ratio, cycle = max_cycle_ratio(len(nodes), edges)
    if analytical._positive_cycle(len(nodes), edges, float(ratio)) is not None:
        raise RuntimeError("a dependency cycle exceeds the computed ratio")
    chain = sorted({nodes[n][0] for n in cycle})
    return ratio, [units[i].text for i in chain]


# ---- ports -------------------------------------------------------------------

def _port_label(subset, units, profile) -> str:
    inside = [(unit, uop) for unit in units for uop in unit.uops if set(uop.ports) <= subset]
    if all(uop.is_store for _, uop in inside):
        return "store_ports"
    if all(profile["ports"][p]["kind"] == "lsu" for p in subset):
        stores = sum(uop.is_store for _, uop in inside)
        return "store_ports" if stores > len(inside) - stores else "load_ports"
    vector = sum(unit.vector for unit, _ in inside)
    return "fp_ports" if vector > len(inside) - vector else "int_ports"


def _memory_port_bound(uops, kind: str) -> float:
    return analytical.port_subset_bound([u for u in uops if u.kind == kind])[0]


# ---- analysis ----------------------------------------------------------------

def _binding(candidates):
    cycles = max(value for _, value in candidates)
    return cycles, next(name for name, value in candidates if value >= cycles - 1e-9)


def analyze(loop, profile: dict) -> X86AnalyticalResult:
    """`loop` is an asm_parser.Loop (is_loop False for straight-line code)."""
    require_x86(profile)
    instructions = loop.instructions
    units = uops_db.build_units(instructions, profile)
    ext = profile["x86_ext"]
    amd = uops_db.is_amd(profile)
    uops = [uop for unit in units for uop in unit.uops]

    issue = sum(u.slots for u in units) / profile["frontend"]["dispatch_width"]
    ports, subset = analytical.port_subset_bound(uops)
    divider = float(sum(u.div_cycles for u in units))
    ratio, chain = precedence_bound(units)
    precedence = float(ratio)
    dsb, fits = dsb_bound(units, profile)
    cache_name = "OpCache" if amd else "DSB"

    predecode, simple = None, ext["decoders"]["simple"]
    if amd:
        decode = amd_decode_bound(instructions, units, profile)
    else:
        predecode = predecode_bound(instructions, ext["predecode_width"], ext["l1i_fetch_bytes_per_cycle"])
        decode = decode_bound(units, simple, loop=False)

    shared = [("Issue", issue), ("Ports", max(ports, divider)), ("Precedence", precedence)]
    front = [("Dec", decode)] if amd else [("Predec", predecode), ("Dec", decode)]
    unrolled = front + shared
    looped = [(cache_name, dsb)] + shared
    t_unrolled, name_unrolled = _binding(unrolled)
    t_loop, name_loop = _binding(looped) if loop.is_loop else (None, None)

    use_dsb = loop.is_loop and fits
    if loop.is_loop and not fits:
        # Too dense for the uop cache: the legacy decoders feed the loop, restarting at the taken branch.
        if not amd:
            decode = decode_bound(units, simple, loop=True)
            unrolled = [("Predec", predecode), ("Dec", decode)] + shared
            t_unrolled, name_unrolled = _binding(unrolled)
        t_loop, name_loop = t_unrolled, name_unrolled
    cycles, component = (t_loop, name_loop) if use_dsb else (t_unrolled, name_unrolled)

    if component == "Ports":
        binding = "divider" if divider > ports else _port_label(subset, units, profile)
    else:
        binding = _LABELS[component]

    unmodeled = list(UNMODELED)
    if profile["id"] == "intel_skylake":
        unmodeled.append(_JCC_ERRATUM)
    if amd:
        unmodeled.append(_AMD_PORTS)
    if "latency_note" in ext:
        unmodeled.append(ext["latency_note"])
    doubled = sorted({u.text for u in units if u.assumed_double})
    if doubled:
        unmodeled.append("Indexed form assumed to take 2 macro-ops (no uops.info measurement): " + "; ".join(doubled))
    fallbacks = sorted({i.text for i in instructions if i.fallback})
    if fallbacks:
        unmodeled.append("No uops.info entry, profile class timing used: " + "; ".join(fallbacks))
    if loop.is_loop and not fits:
        unmodeled.append("Loop does not fit the uop cache; legacy decode throughput is used")
    if len(getattr(loop, "blocks", [])) > 1:
        unmodeled.append("Internal branches: every path is counted")

    load = analytical._balance_ports(uops, len(profile["ports"]))
    return X86AnalyticalResult(
        profile=profile["id"],
        cycles_per_iter=round(cycles, 4),
        ipc=round(len(instructions) / cycles, 3) if cycles else 0.0,
        instructions=len(instructions),
        dispatch_uops=sum(u.slots for u in units),
        port_slots=len(uops),
        binding_bottleneck=binding,
        bounds={**({} if amd else {"predecode": round(predecode, 4)}),
                "decode": round(decode, 4), _LABELS[cache_name]: dsb,
                "dispatch": round(issue, 4), "port_subset": round(ports, 4), "divider": divider,
                "precedence": round(precedence, 4),
                "load_ports": round(_memory_port_bound(uops, "load"), 4),
                "store_ports": round(max(_memory_port_bound(uops, "store_data"),
                                         _memory_port_bound(uops, "store_addr")), 4)},
        port_utilization={p["id"]: round(min(100.0, 100 * load[p["index"]] / cycles), 1) if cycles else 0.0
                          for p in profile["ports"]},
        critical_chain=chain,
        unmodeled=unmodeled,
        t_loop=None if t_loop is None else round(t_loop, 4),
        t_unrolled=round(t_unrolled, 4),
        mode="loop" if use_dsb else "unrolled",
        facile_bottleneck=component,
        bounds_loop={n: round(v, 4) for n, v in looped} if loop.is_loop else {},
        bounds_unrolled={n: round(v, 4) for n, v in unrolled},
    )
