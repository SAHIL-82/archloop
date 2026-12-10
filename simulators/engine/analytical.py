"""Steady-state lower bound on cycles per loop iteration (Facile-style)."""
from dataclasses import asdict, dataclass

from . import model

UNROLL = 8  # enough iterations for loop-carried dependencies (through renamed moves) to settle
TOLERANCE = 1e-6


@dataclass
class AnalyticalResult:
    profile: str
    cycles_per_iter: float
    ipc: float
    instructions: int
    dispatch_uops: int
    port_slots: int
    binding_bottleneck: str
    bounds: dict
    port_utilization: dict
    critical_chain: list
    unmodeled: list

    def to_dict(self):
        return asdict(self)


# ---- precedence ---------------------------------------------------------------

def _dependency_edges(uops, profile):
    """(producer, consumer, latency, iteration distance) over static uop indices."""
    table, deps = model.RenameTable(), []
    for iteration in range(UNROLL):
        for uop in uops:
            deps = table.rename(uop, (iteration, uop.index))
            if iteration == UNROLL - 1:
                for (p_iter, p_index), p_reg, c_reg in deps:
                    weight = model.result_latency(uops[p_index], p_reg, uop, c_reg, profile)
                    yield p_index, uop.index, weight, iteration - p_iter


def _positive_cycle(n, edges, ratio):
    """A cycle with sum(latency - ratio*distance) > 0, or None (Bellman-Ford, longest path)."""
    best, parent = [0.0] * n, [None] * n
    changed = None
    for _ in range(n + 1):
        changed = None
        for producer, consumer, latency, distance in edges:
            value = best[producer] + latency - ratio * distance
            if value > best[consumer] + 1e-9:
                best[consumer], parent[consumer], changed = value, producer, consumer
        if changed is None:
            return None
    node = changed
    for _ in range(n):
        node = parent[node]
    cycle, cursor = [node], parent[node]
    while cursor != node:
        cycle.append(cursor)
        cursor = parent[cursor]
    return cycle[::-1]


def precedence_bound(uops, profile):
    """Maximum latency-to-distance ratio over all dependency cycles, and one cycle achieving it."""
    edges = list(_dependency_edges(uops, profile))
    low, high = 0.0, float(sum(e[2] for e in edges)) + 1
    critical = []
    if _positive_cycle(len(uops), edges, low) is None:
        return 0.0, []
    while high - low > TOLERANCE:
        middle = (low + high) / 2
        cycle = _positive_cycle(len(uops), edges, middle)
        if cycle:
            low, critical = middle, cycle
        else:
            high = middle
    return round(high, 4), sorted(critical)


# ---- ports --------------------------------------------------------------------

def _port_groups(uops):
    groups = {}
    for u in uops:
        if u.ports:
            key = frozenset(u.ports)
            groups[key] = groups.get(key, 0) + u.port_cycles
    return groups


def port_subset_bound(uops):
    """max over port subsets S of (work that can only run inside S) / |S|."""
    groups = _port_groups(uops)
    subsets = set()
    for ports in groups:
        subsets |= {ports} | {ports | other for other in subsets}
        if len(subsets) > 100_000:
            raise model.UnmodeledInstruction("too many distinct port sets")
    best, where = 0.0, frozenset()
    for subset in sorted(subsets, key=lambda s: (len(s), sorted(s))):
        load = sum(work for ports, work in groups.items() if ports <= subset)
        if load / len(subset) > best + TOLERANCE:
            best, where = load / len(subset), subset
    return best, where


def _balance_ports(uops, count):
    """Spread each group's work over its ports so the busiest ports are as idle as possible."""
    groups = sorted(_port_groups(uops).items(), key=lambda kv: (len(kv[0]), sorted(kv[0])))
    share = {ports: {} for ports, _ in groups}
    load = [0.0] * count
    for _ in range(50):
        for ports, work in groups:
            for port, amount in share[ports].items():
                load[port] -= amount
            # water-fill `work` onto the least-loaded eligible ports
            order = sorted(ports, key=lambda p: load[p])
            for used in range(1, len(order) + 1):
                level = (work + sum(load[p] for p in order[:used])) / used
                if used == len(order) or level <= load[order[used]]:
                    break
            share[ports] = {p: level - load[p] for p in order[:used]}
            for port, amount in share[ports].items():
                load[port] += amount
    return load


# ---- memory and front end -------------------------------------------------------

def memory_bounds(uops, profile):
    lsu = profile["memory"]["lsu"]
    loads, stores = sum(u.is_load for u in uops), sum(u.is_store for u in uops)
    mode = model.bandwidth_mode(uops, profile)
    read, write = sum(u.read_bytes for u in uops), sum(u.write_bytes for u in uops)
    combined = (loads + stores) / lsu["sustained_mem_uops"]
    load = max(loads / lsu["burst_loads"], read / mode["read"] if read else 0, combined if loads >= stores else 0)
    store = max(stores / lsu["burst_stores"], stores / lsu["sustained_writes"],
                write / mode["write"] if write else 0, combined if stores > loads else 0)
    return {"load_ports": load, "store_ports": store}


def dispatch_bound(uops, profile):
    frontend, ooo = profile["frontend"], profile["ooo"]
    bound = max(sum(u.slots for u in uops) / frontend["dispatch_width"],
                sum(len(u.instructions) * u.slots for u in uops) / frontend["fetch_width"])
    if ooo["retire_renames_per_cycle"]:
        bound = max(bound, sum(u.rename_entries for u in uops) / ooo["retire_renames_per_cycle"])
    return bound


_KIND_LABEL = {"int": "int_ports", "fp_simd": "fp_ports"}


def _port_label(subset, uops, profile):
    kinds = [profile["ports"][p]["kind"] for p in subset]
    kind = max(set(kinds), key=kinds.count)
    if kind != "lsu":
        return _KIND_LABEL[kind]
    inside = [u for u in uops if u.ports and set(u.ports) <= subset]
    return "store_ports" if sum(u.is_store for u in inside) > sum(u.is_load for u in inside) else "load_ports"


def analyze(loop, profile: dict) -> AnalyticalResult:
    """`loop` is a parser Loop, or a plain list of Instructions."""
    instructions = getattr(loop, "instructions", loop)
    uops = model.build_uops(instructions, profile)
    chain_bound, chain = precedence_bound(uops, profile)
    ports_bound, subset = port_subset_bound(uops)
    memory = memory_bounds(uops, profile)
    front = dispatch_bound(uops, profile)

    # Listed in tie-breaking order.
    candidates = [("dependency_chain", chain_bound), ("load_ports", memory["load_ports"]),
                  ("store_ports", memory["store_ports"])]
    if subset:
        candidates.append((_port_label(subset, uops, profile), ports_bound))
    candidates.append(("dispatch", front))
    cycles = max(value for _, value in candidates)
    binding = next(name for name, value in candidates if value >= cycles - 1e-3)

    load = _balance_ports(uops, len(profile["ports"]))
    return AnalyticalResult(
        profile=profile["id"],
        cycles_per_iter=round(cycles, 4),
        ipc=round(len(instructions) / cycles, 3) if cycles else 0.0,
        instructions=len(instructions),
        dispatch_uops=sum(u.slots for u in uops),
        port_slots=sum(u.port_cycles for u in uops),
        binding_bottleneck=binding,
        bounds={"dispatch": round(front, 4), "port_subset": round(ports_bound, 4),
                "precedence": chain_bound, "load_ports": round(memory["load_ports"], 4),
                "store_ports": round(memory["store_ports"], 4)},
        port_utilization={p["id"]: round(min(100.0, 100 * load[p["index"]] / cycles), 1) if cycles else 0.0
                          for p in profile["ports"]},
        critical_chain=[uops[i].text for i in chain],
        unmodeled=model.unmodeled(loop if hasattr(loop, "blocks") else None, profile),
    )
