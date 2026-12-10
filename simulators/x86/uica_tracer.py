"""uiCA-style cycle-level pipeline trace of one x86-64 loop (or block).

Uop cache (or legacy decode) -> uop queue -> renamer, which binds each uop to a port as it issues
-> one dispatch per port per cycle -> in-order retirement. Widths, queue, scheduler and register
file sizes come from the profile. Port choice (`x86_ext.pipes.selection`):

    uica_skl       uiCA's measured Skylake rules
    uica_wide      the same rules over Raptor Cove's wider groups, rotating loads and stores
    least_loaded   AMD: the eligible port with the least queued work

Returns the M-series `SimResult`, with `archloop-sim-trace` events.
"""
import math
from collections import Counter, deque

from simulators.engine.ooo_sim import SimResult
from simulators.x86 import facile_engine, uops_db

MAX_CYCLES = 1_000_000
ARCHITECTURAL = {"int": 16, "vec": 32}  # physical registers that hold committed state

# Stall causes -> the fixed vocabulary of sim_trace.schema.json (`cause` keeps the real one).
_REASONS = {"ROB_FULL": "ROB_FULL", "RS_FULL": "ROB_FULL", "IDQ_EMPTY": "fetch_empty",
            "ISSUE_WIDTH": "DISPATCH_WIDTH", "PORT_CONTENTION": "PORT_CONTENTION", "RAW_DEP": "RAW_DEP",
            "PRF_INT_FULL": "PRF_INT_FULL", "PRF_FP_FULL": "PRF_FP_FULL"}


def _zero_cycle(eliminated) -> dict:
    """The schema names no LEA or immediate elimination: both are moves, with `cause` saying which."""
    if eliminated in ("lea_elim", "imm_elim"):
        return {"zero_cycle": "move_elim", "cause": eliminated}
    return {"zero_cycle": eliminated} if eliminated else {}


class _Value:
    __slots__ = ("ready",)

    def __init__(self, ready=None):
        self.ready = ready  # cycle from which consumers may dispatch; None until the producer does


class _Uop:
    __slots__ = ("seq", "run", "spec", "sources", "port")

    def __init__(self, run, spec, sources):
        self.run, self.spec, self.sources, self.port = run, spec, sources, None
        self.seq = run.seq

    def ready(self, cycle) -> bool:
        return all(v.ready is not None and v.ready <= cycle for v in self.sources)


class _Run:
    """One dynamic instance of a unit."""

    def __init__(self, seq, iteration, unit):
        self.seq, self.iteration, self.unit = seq, iteration, unit
        self.pending = len(unit.uops)  # uops not yet dispatched
        self.computes = sum(u.kind == "compute" for u in unit.uops)
        self.done_at = None
        self.finish = 0
        self.slots_left = unit.slots
        self.loaded = _Value() if any(u.kind == "load" for u in unit.uops) else None
        self.computed = _Value() if self.computes else None
        self.results = {}  # register -> _Value
        self.inputs = None  # set at rename
        self.addresses = None
        self.divided = False  # has claimed the divider
        self.registers = {"int": 0, "vec": 0}  # physical registers held until retirement
        if not unit.eliminated:
            for name in unit.writes:
                if name != "flags":
                    self.registers["vec" if name.startswith(("zmm", "k")) else "int"] += 1


def _split_slots(unit) -> list:
    """Which micro-ops each fused-domain slot carries, as evenly as they divide."""
    each, surplus = divmod(len(unit.uops), unit.slots)
    slots, cursor = [], 0
    for k in range(unit.slots):
        take = each + (k < surplus)
        slots.append(unit.uops[cursor:cursor + take])
        cursor += take
    return slots


class _PortPicker:
    """Binds each uop to a port at issue."""

    def __init__(self, profile):
        pipes = uops_db.Pipes(profile)
        self.policy = pipes.config["selection"]
        groups = [pipes.load] + ([pipes.store_addr, pipes.store_data] if self.policy == "uica_wide" else [])
        self.rotation = {group: 0 for group in groups}
        self.queued = [0] * len(pipes.index)  # port-cycles waiting
        self.snapshot = list(self.queued)

    def start_cycle(self):
        self.snapshot = list(self.queued)

    def pick(self, ports, slot: int, cycles: int = 1) -> int:
        if self.policy == "least_loaded":
            port = min(ports, key=lambda p: (self.queued[p], p))
        elif ports in self.rotation:
            turn = self.rotation[ports]
            port = ports[turn]
            self.rotation[ports] = (turn + 1) % len(ports)
        elif len(ports) == 1:
            port = ports[0]
        else:
            order = sorted(ports, key=lambda p: (self.snapshot[p], -p))
            low, second = order[0], order[1]
            if self.snapshot[second] - self.snapshot[low] >= 3:
                second = low
            port = low if slot % 2 == 0 else second
        self.queued[port] += cycles
        return port


def _schedulers(profile):
    """(capacity by scheduler name, scheduler name of each port)."""
    scheduler = profile["x86_ext"]["scheduler"]
    if scheduler["model"] == "unified":
        return {"unified": scheduler["unified_entries"]}, ["unified"] * len(profile["ports"])
    split = "int_alu_entries" in scheduler
    capacity = {"fp": scheduler["fp_entries"]}
    if split:
        capacity.update(alu=scheduler["int_alu_entries"], agu=scheduler["int_agu_entries"])
    else:
        capacity["int"] = scheduler["int_entries"]
    names = {"fp_simd": "fp", "lsu": "agu" if split else "int", "int": "alu" if split else "int"}
    return capacity, [names[p["kind"]] for p in profile["ports"]]


class _FrontEnd:
    """Delivers fused uops of one unit stream into the uop queue."""

    def __init__(self, units, profile, loop, use_dsb):
        self.units, self.loop, self.use_dsb = units, loop, use_dsb
        cache = profile["x86_ext"]["uop_cache"]
        ports = cache["read_ports"] or 1
        self.chunks = ports if use_dsb else 1  # windows delivered per cycle
        self.width, self.window = cache["width"] // ports, cache["window_bytes"]
        self.simple = profile["x86_ext"]["decoders"]["simple"]
        self.amd = uops_db.is_amd(profile)
        self.decode_width = profile["frontend"]["decode_width"]
        self.fetch_bytes = profile["x86_ext"]["l1i_fetch_bytes_per_cycle"]
        self.stall = 0

    def _decode_amd(self, position: int):
        count, instructions, size = 0, 0, 0
        for unit in self.units[position:]:
            instructions += len(unit.instructions)
            size += sum(i.length for i in unit.instructions)
            if count and (instructions > self.decode_width or size > self.fetch_bytes):
                break
            count += 1
            if unit.uops_ms:
                return count, math.ceil(unit.uops_ms / 4)
        return count, 0

    def deliver(self, position: int, room: int) -> int:
        """How many units, starting at `position` of the block, arrive this cycle."""
        if self.stall:
            self.stall -= 1
            return 0
        units = self.units
        if self.use_dsb:
            window = units[position].instructions[0].offset // self.window
            count, uops = 0, 0
            while position + count < len(units):
                unit = units[position + count]
                if (unit.instructions[0].offset // self.window != window
                        or (count and uops + unit.decoded_uops > self.width)):
                    break
                if sum(u.slots for u in units[position:position + count + 1]) > room:
                    break
                count, uops = count + 1, uops + unit.decoded_uops
            return count
        if self.amd:
            count, extra = self._decode_amd(position)
        else:
            count, extra = facile_engine.decode_groups(units, position, self.simple, self.loop)
        if sum(u.slots for u in units[position:position + count]) > room:
            return 0
        self.stall = extra
        return count


def default_iterations(units) -> int:
    return max(240, math.ceil(1000 / len(units)))


def simulate(loop, profile: dict, iterations: int = None, events: bool = True) -> SimResult:
    """Run `loop` for `iterations` copies; cycles per iteration come from the second half."""
    facile_engine.require_x86(profile)
    steady = facile_engine.analyze(loop, profile)
    units = uops_db.build_units(loop.instructions, profile)
    iterations = iterations or default_iterations(units)
    if iterations < 2:
        raise ValueError("need at least 2 iterations to time a steady state")
    ports = profile["ports"]
    ext, ooo = profile["x86_ext"], profile["ooo"]
    rob_size = ooo["rob_entries"]
    idq_size, width = ext["idq_entries"], profile["frontend"]["dispatch_width"]
    retire_width = ext["retire_width"]
    capacity, scheduler_of = _schedulers(profile)
    free = {name: ext["prf"][name] - ARCHITECTURAL[name] for name in ARCHITECTURAL}
    use_dsb = loop.is_loop and facile_engine.dsb_bound(units, profile)[1]
    front = _FrontEnd(units, profile, loop.is_loop, use_dsb)
    picker = _PortPicker(profile)
    layout = [_split_slots(u) for u in units]

    trace, stalls, breakdown = [], Counter(), Counter()
    idq = deque()  # (run, uop specs of one slot)
    rob = deque()  # runs, one entry per issued slot
    queues = [[] for _ in ports]  # per-port uops in age order
    registers, runs = {}, []
    ready_value = _Value(0)
    waiting = Counter()  # uops in each scheduler
    port_free = [0] * len(ports)
    position, iteration, retired_slots, total_slots = 0, 0, 0, iterations * sum(u.slots for u in units)
    port_total = [0] * len(ports)
    divider_free, max_inflight, cycle = 0, 0, 0

    def emit(comp, kind, run, **extra):
        if events:
            trace.append({"c": cycle, "core": 0, "comp": comp, "kind": kind, "seq": run.seq,
                          "pc": f"0x{run.unit.instructions[0].offset:x}", "insn": run.unit.text, "flags": 0, **extra})

    def stall(cause, run, detail=1):
        causes.append(cause)
        emit("issue" if cause in ("RAW_DEP", "PORT_CONTENTION") else "dispatch", "stall", run,
             reason=_REASONS[cause], cause=cause, detail=detail)

    def rename(run):
        unit = run.unit
        if unit.eliminated in ("move_elim", "lea_elim", "imm_elim") and unit.data_reads:
            value = registers.get(unit.data_reads[0], ready_value)
            run.results = {reg: value for reg in unit.writes}
        elif unit.eliminated or not any(u.kind in ("load", "compute") for u in unit.uops):
            run.results = {reg: ready_value for reg in unit.writes}
        else:
            run.results = {reg: _Value() for reg in unit.writes}
        run.inputs = [registers.get(r, ready_value) for r in unit.data_reads]
        run.addresses = [registers.get(r, ready_value) for r in unit.addr_regs]
        registers.update(run.results)

    def sources(run, kind):
        if kind == "load":
            return run.addresses
        loaded = [run.loaded] if run.loaded else []
        if kind == "compute":
            return run.inputs + loaded
        data = [run.computed] if run.computed else run.inputs + loaded
        if kind == "store_addr":  # with no store-data uop, it also stands for the data
            has_data = any(u.kind == "store_data" for u in run.unit.uops)
            return run.addresses if has_data else run.addresses + data
        return data

    def dispatched(uop):
        """Publish the results this uop produces, and note when its work ends."""
        run, unit, kind = uop.run, uop.run.unit, uop.spec.kind
        latency = max(unit.latency.values(), default=1)
        if kind == "load":
            latency = unit.load_latency
            run.loaded.ready = cycle + latency
            if not run.computes:
                for value in run.results.values():
                    value.ready = cycle + latency
        elif kind == "compute":
            run.computes -= 1
            if not run.computes:
                run.computed.ready = cycle + latency
                for register, value in run.results.items():
                    value.ready = cycle + unit.latency[register]
        else:
            latency = 1
        run.finish = max(run.finish, cycle + latency)
        run.pending -= 1
        if not run.pending:
            run.done_at = run.finish
        return latency

    while retired_slots < total_slots:
        if cycle >= MAX_CYCLES:
            raise RuntimeError("simulation did not converge")
        causes = []

        # retire
        budget = retire_width
        while budget and rob and rob[0].done_at is not None and rob[0].done_at <= cycle:
            run = rob.popleft()
            budget -= 1
            retired_slots += 1
            run.slots_left -= 1
            if not run.slots_left:
                for name, count in run.registers.items():
                    free[name] += count
                emit("pipe", "insn_execute", run)

        # dispatch: each free port takes its oldest ready uop
        issued = 0
        for number, queue in enumerate(queues):
            chosen = None
            if cycle >= port_free[number]:
                for k, uop in enumerate(queue):
                    divides = uop.run.unit.div_cycles and uop.spec.kind == "compute" and not uop.run.divided
                    if uop.ready(cycle) and not (divides and cycle < divider_free):
                        chosen = k
                        break
            if chosen is None:
                if queue:
                    busy = cycle < port_free[number] and any(u.ready(cycle) for u in queue)
                    stall("PORT_CONTENTION" if busy else "RAW_DEP", queue[0].run, len(queue))
                continue
            uop = queue.pop(chosen)
            if any(other.ready(cycle) for other in queue):
                stall("PORT_CONTENTION", uop.run, len(queue))
            if uop.run.unit.div_cycles and uop.spec.kind == "compute" and not uop.run.divided:
                uop.run.divided = True
                divider_free = cycle + uop.run.unit.div_cycles
            port_free[number] = cycle + uop.spec.port_cycles
            picker.queued[number] -= uop.spec.port_cycles
            port_total[number] += 1
            waiting[scheduler_of[number]] -= 1
            latency = dispatched(uop)
            emit("issue", "issue", uop.run, pipe=number, slot=issued)
            emit("pipe", "stage_enter", uop.run, pipe=number, stage=1, latency=int(latency))
            issued += 1

        # rename and issue into the schedulers
        picker.start_cycle()
        for slot in range(width):
            if not idq:
                if iteration < iterations:
                    stall("IDQ_EMPTY", runs[-1] if runs else _Run(0, 0, units[0]), width - slot)
                break
            run, specs = idq[0]
            if len(rob) >= rob_size:
                stall("ROB_FULL", run)
                break
            needed = Counter(scheduler_of[spec.ports[0]] for spec in specs)
            if any(waiting[name] + count > capacity[name] for name, count in needed.items()):
                stall("RS_FULL", run)
                break
            if run.inputs is None:  # first slot of this instruction
                short = [name for name, count in run.registers.items() if count > free[name]]
                if short:
                    stall("PRF_INT_FULL" if short[0] == "int" else "PRF_FP_FULL", run)
                    break
                for name, count in run.registers.items():
                    free[name] -= count
                rename(run)
                emit("rename", "rename", run, **_zero_cycle(run.unit.eliminated))
                emit("dispatch", "dispatch", run, slot=slot, fused=len(run.unit.instructions) > 1)
                if not run.unit.uops:
                    run.done_at = cycle + 1
            idq.popleft()
            rob.append(run)
            for spec in specs:
                uop = _Uop(run, spec, sources(run, spec.kind))
                uop.port = picker.pick(spec.ports, slot, spec.port_cycles)
                queues[uop.port].append(uop)
                waiting[scheduler_of[uop.port]] += 1
        else:
            if idq:
                stall("ISSUE_WIDTH", idq[0][0], len(idq))
        max_inflight = max(max_inflight, len(rob))

        # front end
        for _ in range(front.chunks):
            if iteration >= iterations:
                break
            for _ in range(front.deliver(position, idq_size - len(idq))):
                run = _Run(len(runs), iteration, units[position])
                runs.append(run)
                emit("fetch", "fetch", run)
                for specs in layout[position]:
                    idq.append((run, specs))
                position += 1
            if position == len(units):
                position, iteration = 0, iteration + 1

        for cause in set(causes):
            stalls[cause] += 1
        breakdown["issue" if issued else (causes[0] if causes else "pipeline fill / drain")] += 1
        cycle += 1

    # Time iterations by when their work completes, as the M-series simulator does.
    finished, latest = [], 0
    for k in range(iterations):
        body = runs[k * len(units):(k + 1) * len(units)]
        latest = max(latest, max(r.done_at for r in body))
        finished.append(latest)
    half = iterations // 2
    per_iter = (finished[-1] - finished[half - 1]) / (iterations - half)
    instructions = len(loop.instructions)
    total = instructions * iterations
    header = {"schema": "archloop-sim-trace", "version": 1, "profile": profile["id"], "cores": 1,
              "ports": [{"index": p["index"], "id": p["id"]} for p in ports]}
    report = [{
        "core": 0, "cycles": cycle, "retired": total,
        "ipc": round(total / cycle, 3), "cpi": round(cycle / total, 3),
        "dispatch_rate": round(total_slots / cycle, 3),
        "breakdown": [{"name": name, "count": count} for name, count in breakdown.most_common()],
        "single": [], "bottleneck": steady.binding_bottleneck,
    }]
    return SimResult(
        profile=profile["id"], cycles=cycle, iterations=iterations, cycles_per_iter=round(per_iter, 4),
        ipc=round(instructions / per_iter, 3) if per_iter else 0.0, stalls=dict(stalls),
        max_inflight=max_inflight, peak_prf={},
        port_busy={p["id"]: port_total[p["index"]] for p in ports},
        header=header, events=trace, report=report, unmodeled=steady.unmodeled,
    )
