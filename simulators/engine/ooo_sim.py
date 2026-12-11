"""Cycle-level out-of-order simulation of a hot loop, emitting sim_trace events.

Per cycle: retire, issue, rename/dispatch, fetch. A uop dispatched in cycle c can
issue from c+1.
"""
import json
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path

from . import analytical, model
from .memory import IdealL1Oracle

MAX_CYCLES = 1_000_000


@dataclass
class _Dyn:
    seq: int
    iteration: int
    uop: model.Uop
    deps: list = field(default_factory=list)  # [(producer _Dyn, latency)]
    issued_at: int = None
    done_at: int = None
    prf: list = field(default_factory=list)  # [(arch reg, cost)]
    forward_fail: str = None


@dataclass
class _Group:
    cycle: int
    uops: list = field(default_factory=list)
    renames: int = 0


@dataclass
class SimResult:
    profile: str
    cycles: int
    iterations: int
    cycles_per_iter: float
    ipc: float
    stalls: dict  # cause -> cycles in which it occurred
    max_inflight: int  # uops in the ROB
    peak_prf: dict
    port_busy: dict
    header: dict
    events: list
    report: list
    unmodeled: list

    def trace(self, card: dict = None) -> dict:
        card = card or {
            "functional_status": "not_run", "predicted_speedup_range": None, "directional_confidence": "WithinNoise",
            "bottleneck_before": None, "bottleneck_after": None, "calibration_note": "single kernel, no comparison",
        }
        return {"header": self.header, "events": self.events, "report": self.report, "verification_card": card}


def write_jsonl(trace: dict, path) -> Path:
    """Header line then one event per line; report and card go in a <name>.report.json sidecar."""
    path = Path(path)
    with path.open("w") as out:
        for record in [trace["header"], *trace["events"]]:
            out.write(json.dumps(record, separators=(",", ":")) + "\n")
    sidecar = path.with_suffix(".report.json")
    sidecar.write_text(json.dumps({k: trace[k] for k in ("report", "verification_card")}, indent=2) + "\n")
    return path


class _Resources:
    """ROB, physical registers, load/store queues and branch slots."""

    def __init__(self, profile, lsq_causes=("LSQ_FULL", "LSQ_FULL")):
        self.lsq_causes = lsq_causes
        ooo = profile["ooo"]
        self.ooo = ooo
        self.coalesced = ooo["rob_model"] == "dual_coalesced"
        self.groups = deque()
        self.rob_uops = 0
        self.renames = 0
        self.loads = self.stores = self.branches = 0

        arch = model.ARCH_REGISTERS[profile["isa"]["arch"]]
        # The int file is counted in 32-bit halves so that packing is exact.
        self.packed = ooo["prf_int_32_packed"] is not None
        sizes = {"int": ooo["prf_int_64"], "fp": ooo["prf_fp_vec"], "flags": ooo["prf_flags"]}
        self.unit = {"int": 2, "fp": 1, "flags": 1}
        self.capacity = {f: None if n is None else n * self.unit[f] for f, n in sizes.items()}
        self.used = {f: arch[f] * self.unit[f] for f in arch}
        self.peak = dict(self.used)
        self.committed = {}  # arch reg -> cost of its architectural mapping

    def cost(self, uop, reg):
        file = model.reg_file(reg)
        if file != "int":
            return 1
        return 1 if self.packed and uop.instructions[-1].dst_bits.get(reg) == 32 else 2

    def blocker(self, uop, group):
        """The first resource that cannot take this uop, or None."""
        ooo = self.ooo

        def over(used, extra, limit):
            return limit is not None and used + extra > limit

        if self.coalesced:
            needs_group = group is None or len(group.uops) >= (ooo["coalesced_group_max_uops"] or 1)
            if needs_group and over(len(self.groups), 1, ooo["coalesced_groups"]):
                return "ROB_FULL"
            if over(self.renames, uop.rename_entries, ooo["rename_retire_entries"]):
                return "ROB_FULL"
        elif over(self.rob_uops, 1, ooo["rob_entries"]):
            return "ROB_FULL"
        if not uop.eliminated:
            need = Counter()
            for reg in uop.dsts:
                need[model.reg_file(reg)] += self.cost(uop, reg)
            for file, cause in (("int", "PRF_INT_FULL"), ("fp", "PRF_FP_FULL"), ("flags", "PRF_FLAGS_FULL")):
                if need[file] and over(self.used[file], need[file], self.capacity[file]):
                    return cause
        if uop.is_load and over(self.loads, 1, ooo["load_queue"]):
            return self.lsq_causes[0]
        if uop.is_store and over(self.stores, 1, ooo["store_queue"]):
            return self.lsq_causes[1]
        if uop.is_branch and over(self.branches, 1, ooo["max_in_flight_branches"]):
            return "BRANCH_LIMIT"
        return None

    def allocate(self, dyn, cycle):
        uop = dyn.uop
        group = self.groups[-1] if self.groups else None
        limit = (self.ooo["coalesced_group_max_uops"] or 1) if self.coalesced else 1
        if group is None or group.cycle != cycle or len(group.uops) >= limit:
            group = _Group(cycle)
            self.groups.append(group)
        group.uops.append(dyn)
        group.renames += uop.rename_entries
        self.rob_uops += 1
        self.renames += uop.rename_entries
        self.loads += uop.is_load
        self.stores += uop.is_store
        self.branches += uop.is_branch
        for reg in (uop.instructions[0].dst_regs if uop.eliminated else uop.dsts):
            cost = 0 if uop.eliminated else self.cost(uop, reg)  # eliminated moves share a register
            file = model.reg_file(reg)
            self.used[file] += cost
            self.peak[file] = max(self.peak[file], self.used[file])
            dyn.prf.append((reg, cost))

    def release(self, dyn):
        uop = dyn.uop
        self.rob_uops -= 1
        self.renames -= uop.rename_entries
        self.loads -= uop.is_load
        self.stores -= uop.is_store
        self.branches -= uop.is_branch
        for reg, cost in dyn.prf:
            file = model.reg_file(reg)
            self.used[file] -= self.committed.get(reg, self.unit[file])
            self.committed[reg] = cost

    def open_group(self, cycle):
        group = self.groups[-1] if self.groups else None
        return group if group and group.cycle == cycle else None


def _fetch_cost(uop) -> int:
    return 0 if uop.cracked else len(uop.instructions) * uop.slots


def simulate(loop, profile: dict, iterations: int = None, oracle=None, trace=None,
             fetch_gate=None, backend=None) -> SimResult:
    """`loop` is a parser Loop or a list of Instructions. Steady state is measured over iterations N/2..N.

    trace: addresses for store-to-load forwarding; taken from the oracle when it has one.
    fetch_gate(index, cycle, dyns) -> bool: a front-end model; False holds dyns[index] back this cycle.
    It is asked last, so True means the uop is fetched. Without one the front end never stalls.
    backend: a core-specific scheduler (see oryon/backend.py). It may retime and crack the uops, adds
    its own dispatch blockers and picks the ports at issue. Without one, any eligible free port is used.
    """
    oracle = oracle or IdealL1Oracle()
    trace = trace or getattr(oracle, "trace", None)
    iterations = iterations or getattr(oracle, "default_iterations", 16)
    if iterations < 2:
        raise ValueError("iterations must be at least 2")
    instructions = getattr(loop, "instructions", loop)
    static = model.build_uops(instructions, profile)
    if backend:
        static = backend.expand(static)

    table, dyns = model.RenameTable(), []
    stores = backend.store_queue(trace, profile) if backend else model.StoreQueue(trace, profile)
    for iteration in range(iterations):
        for uop in static:
            dyn = _Dyn(len(dyns), iteration, uop)
            dyn.deps = [(dyns[tag], model.result_latency(dyns[tag].uop, p_reg, uop, c_reg, profile))
                        for tag, p_reg, c_reg in table.rename(uop, dyn.seq)]
            for tag, weight, cause in stores.rename(uop, dyn.seq, iteration):
                dyn.deps.append((dyns[tag], weight))
                dyn.forward_fail = dyn.forward_fail or cause
            if uop.after:
                dyn.deps += [(sibling, 0) for sibling in dyns[-uop.after:]]
            dyns.append(dyn)

    frontend, ooo, lsu = profile["frontend"], profile["ooo"], profile["memory"]["lsu"]
    resources = _Resources(profile, backend.lsq_causes) if backend else _Resources(profile)
    mode = model.bandwidth_mode(static, profile)
    tokens = {"read": mode["read"], "write": mode["write"]}
    ports = profile["ports"]
    free_at, port_total = [0] * len(ports), [0] * len(ports)
    extra_latency = {}  # seq -> oracle latency of a load

    events, stalls, breakdown = [], Counter(), Counter()
    fetch_queue, waiting = deque(), []
    next_fetch, retired_uops, max_inflight = 0, 0, 0
    cycle = 0

    # A back end may trace only the first iterations of a long run; counts and timing cover all of it.
    traced = len(static) * backend.event_iterations if backend else None

    def emit(comp, kind, dyn, **extra):
        if traced is not None and dyn.seq >= traced:
            return
        events.append({"c": cycle, "core": 0, "comp": comp, "kind": kind, "seq": dyn.seq,
                       "pc": f"0x{dyn.uop.pc:x}", "insn": dyn.uop.text, "flags": 0, **extra})

    def stall(cause, dyn, count=1):
        stalls[cause] += 1
        cycle_causes.append(cause)
        emit("issue" if cause in ("RAW_DEP", "PORT_CONTENTION", "LSU_BANDWIDTH", "ISSUE_WIDTH") else "dispatch",
             "stall", dyn, reason=cause, detail=count)

    while retired_uops < len(dyns):
        if cycle >= MAX_CYCLES:
            raise RuntimeError("simulation did not converge")
        cycle_causes = []

        # ---- retire (in order) ------------------------------------------------
        groups_left = ooo["retire_groups_per_cycle"] or frontend["dispatch_width"]
        renames_left = ooo["retire_renames_per_cycle"]
        first_group = True
        while resources.groups and groups_left:
            group = resources.groups[0]
            if any(d.done_at is None or d.done_at > cycle for d in group.uops):
                break
            if renames_left is not None and group.renames > renames_left and not first_group:
                break
            resources.groups.popleft()
            groups_left -= 1
            first_group = False
            if renames_left is not None:
                renames_left -= group.renames
            for dyn in group.uops:
                resources.release(dyn)
                emit("pipe", "insn_execute", dyn)
                retired_uops += 1

        # ---- issue (oldest ready first) ----------------------------------------
        for kind in ("read", "write"):
            tokens[kind] = min(tokens[kind] + mode[kind], mode[kind])
        used = Counter()
        issued, blocked = 0, {}
        still_waiting = []
        for dyn in waiting:
            uop = dyn.uop
            cause = None
            if any(p.issued_at is None
                   or p.issued_at + latency + extra_latency.get(p.seq, 0) > cycle for p, latency in dyn.deps):
                cause = "RAW_DEP"
            else:
                if backend:
                    claim, cause = backend.select(dyn, cycle, free_at, issued)
                else:
                    candidates = [p for p in uop.ports if free_at[p] <= cycle]
                    cause = None if candidates else "PORT_CONTENTION"
                if cause is None and (uop.is_load or uop.is_store):
                    memory_ops = used["load"] + used["store"]
                    if (memory_ops >= lsu["sustained_mem_uops"]
                            or uop.is_load and (used["load"] >= lsu["burst_loads"] or tokens["read"] <= 0)
                            or uop.is_store and (used["store"] >= min(lsu["burst_stores"], lsu["sustained_writes"])
                                                 or tokens["write"] <= 0)):
                        cause = "LSU_BANDWIDTH"
            if cause:
                still_waiting.append(dyn)
                entry = blocked.setdefault(cause, [dyn, 0])
                entry[1] += 1
                continue

            if not backend:
                port = min(candidates, key=lambda p: (port_total[p], len(ports[p]["capabilities"]), p))
                claim = [(port, uop.port_cycles)]
            for claimed, busy in claim:
                free_at[claimed] = cycle + busy
                port_total[claimed] += busy
            port = claim[0][0]
            if backend:
                backend.issued(dyn)
            latency = model.completion_latency(uop, profile)
            if uop.is_load or uop.is_store:
                used["load" if uop.is_load else "store"] += 1
                tokens["read"] -= uop.read_bytes
                tokens["write"] -= uop.write_bytes
                access = oracle.access(static_index=uop.index, iteration=dyn.iteration,
                                       bytes=uop.read_bytes + uop.write_bytes, is_store=uop.is_store, cycle=cycle)
                forwarded = any(p.uop.is_store for p, _ in dyn.deps)
                if uop.is_store:
                    latency += access.queue_delay  # backpressure: the store queue cannot drain faster
                elif not forwarded:
                    extra_latency[dyn.seq] = access.extra_latency
                    latency += access.extra_latency
                    for name in access.causes:
                        stall(name, dyn, access.extra_latency)
                if dyn.forward_fail:
                    stall(dyn.forward_fail, dyn, stores.fail_cycles(dyn.forward_fail) if backend
                          else profile["memory"]["stlf_rules"]["multi_store_cross_64b_fail_cycles"])
            dyn.issued_at, dyn.done_at = cycle, cycle + latency
            emit("issue", "issue", dyn, pipe=port, slot=issued)
            emit("pipe", "stage_enter", dyn, pipe=port, stage=1, latency=latency)
            issued += 1
        waiting = still_waiting
        for cause, (dyn, count) in blocked.items():
            stall(cause, dyn, count)

        # ---- rename / dispatch ----------------------------------------------
        slots = 0
        while fetch_queue and (slots < frontend["dispatch_width"] or not fetch_queue[0].uop.slots):
            dyn = fetch_queue[0]
            uop = dyn.uop
            cause = resources.blocker(uop, resources.open_group(cycle)) or (backend and backend.blocker(uop))
            if cause:
                stall(cause, dyn)
                break
            fetch_queue.popleft()
            slots += uop.slots
            resources.allocate(dyn, cycle)
            if backend:
                backend.dispatched(dyn, resources)
            max_inflight = max(max_inflight, resources.rob_uops)
            emit("rename", "rename", dyn, **({"zero_cycle": uop.eliminated} if uop.eliminated else {}))
            if uop.eliminated or not uop.ports:
                dyn.done_at = cycle  # never reaches a scheduler
            else:
                emit("dispatch", "dispatch", dyn, fused=len(uop.instructions) > 1)
                waiting.append(dyn)
        else:
            if fetch_queue:
                stall("DISPATCH_WIDTH", fetch_queue[0], len(fetch_queue))

        # ---- fetch -------------------------------------------------------------
        room = frontend["fetch_width"]
        while (next_fetch < len(dyns) and len(fetch_queue) < 2 * frontend["dispatch_width"]
               and room >= _fetch_cost(dyns[next_fetch].uop)
               and (fetch_gate is None or fetch_gate(next_fetch, cycle, dyns))):
            dyn = dyns[next_fetch]
            room -= _fetch_cost(dyn.uop)
            emit("fetch", "fetch", dyn)
            fetch_queue.append(dyn)
            next_fetch += 1

        breakdown["issue" if issued else (cycle_causes[0] if cycle_causes else "pipeline fill / drain")] += 1
        cycle += 1

    # Time each iteration by when its work completes, not when it retires: retire
    # groups straddle iteration boundaries and would skew the two window ends.
    finished, latest = [], 0
    for iteration in range(iterations):
        body = dyns[iteration * len(static):(iteration + 1) * len(static)]
        latest = max(latest, max(d.done_at for d in body))
        finished.append(latest)
    half = iterations // 2
    per_iter = (finished[-1] - finished[half - 1]) / (iterations - half)
    total_instructions = len(instructions) * iterations
    # A backend classifies its own bottleneck: its traces are indexed by cracked uops, which the
    # analytical model does not build.
    bottleneck = "unclassified" if backend else \
        analytical.analyze(loop, profile, memory=getattr(oracle, "stats", None), trace=trace).binding_bottleneck
    header = {"schema": "archloop-sim-trace", "version": 1, "profile": profile["id"], "cores": 1,
              "ports": [{"index": p["index"], "id": p["id"]} for p in ports]}
    report = [{
        "core": 0, "cycles": cycle, "retired": total_instructions,
        "ipc": round(total_instructions / cycle, 3), "cpi": round(cycle / total_instructions, 3),
        "dispatch_rate": round(sum(d.uop.slots for d in dyns) / cycle, 3),
        "breakdown": [{"name": name, "count": count} for name, count in breakdown.most_common()],
        "single": [], "bottleneck": bottleneck,
    }]
    return SimResult(
        profile=profile["id"], cycles=cycle, iterations=iterations, cycles_per_iter=round(per_iter, 4),
        ipc=round(len(instructions) / per_iter, 3) if per_iter else 0.0, stalls=dict(stalls),
        max_inflight=max_inflight,
        peak_prf={f: n / resources.unit[f] for f, n in resources.peak.items()},
        port_busy={p["id"]: port_total[p["index"]] for p in ports},
        header=header, events=events, report=report,
        unmodeled=model.unmodeled(loop if hasattr(loop, "blocks") else None, profile, hasattr(oracle, "stats")),
    )
