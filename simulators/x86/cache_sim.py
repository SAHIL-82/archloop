"""64-byte set-associative L1D / L2 / L3 and TLB model for the x86 targets.

Reuses the M-series `CacheModel` (TLBs, stride prefetcher, traffic counters) and changes only
how a line is filled, by the profile's L3 policy:

    inclusive          (Skylake)      memory fills L3 and L2; an L3 eviction removes the line above
    non_inclusive      (Raptor Cove)  memory fills L2; L2 victims go to L3; an L3 hit stays there
    exclusive_victim   (Zen 4/5)      L3 holds only L2 victims; a hit moves the line back to L2

Single core: no coherence traffic and no contention. `Traffic` calls the L3 "SLC".
"""
import math
import random
from dataclasses import dataclass

from simulators.engine.memory import CacheModel, Traffic
from simulators.engine.trace_gen import AddressUnderivable, TraceUnknown
from simulators.x86 import uops_db

PAGE_4K, PAGE_2M = 4096, 2 * 1024 * 1024
LINE = 64


class X86CacheModel(CacheModel):
    def __init__(self, profile: dict, page_bytes: int = PAGE_4K):
        super().__init__(profile)
        self.page = page_bytes
        self.policy = profile["x86_ext"]["l3_policy"]

    def _write_dram(self):
        self.traffic.dram_write_bytes += LINE
        return [("dram", LINE)]

    def _into_l3(self, line: int, dirty: bool) -> list:
        """Insert into L3. An inclusive L3 takes the line's copies above with it when it evicts."""
        victim = self.slc.insert(line, dirty)
        if victim is None:
            return []
        old, old_dirty = victim
        if self.policy == "inclusive":
            above = [self.l1.remove(old), self.l2.remove(old)]
            old_dirty = old_dirty or any(above)
        return self._write_dram() if old_dirty else []

    def _into_l2(self, line: int, dirty: bool) -> list:
        victim = self.l2.insert(line, dirty)
        if victim is None:
            return []
        old, old_dirty = victim
        if self.policy == "inclusive":  # already in L3: only a dirty bit moves down
            return self._into_l3(old, old_dirty) if old_dirty else []
        return self._into_l3(old, old_dirty)

    def _fill(self, line: int, is_store: bool):
        """Serve one L1 line. Returns (level, link transfers)."""
        if self.policy == "exclusive_victim":
            return super()._fill(line, is_store)
        if self.l1.touch(line, is_store):
            return "L1", []
        traffic = self.traffic
        transfers = [("l2", LINE)]
        if self.l2.touch(line):
            level = "L2"
        else:
            if self.slc.touch(line):
                level = "SLC"
                traffic.slc_bytes += LINE
                transfers.append(("slc", LINE))
            else:
                level = "DRAM"
                traffic.dram_read_bytes += LINE
                transfers.append(("dram", LINE))
                if self.policy == "inclusive":
                    transfers += self._into_l3(line, False)
            transfers += self._into_l2(line, False)
        traffic.l2_bytes += LINE
        victim = self.l1.insert(line, is_store)
        if victim and victim[1]:  # dirty L1 line written back to L2
            traffic.l2_bytes += LINE
            transfers.append(("l2", LINE))
            if not self.l2.touch(victim[0], True):
                transfers += self._into_l2(victim[0], True)
        return level, transfers

    def lines_in(self, level: str) -> set:
        cache = {"L1": self.l1, "L2": self.l2, "L3": self.slc}[level]
        return {line for entries in cache.sets for line in entries}


# ---- address streams ----------------------------------------------------------

@dataclass(frozen=True)
class Stream:
    """One memory instruction's addresses: base + offset + (iteration * stride) mod array_bytes."""
    base: int
    stride: int = 0  # bytes per iteration; 0 for a fixed address
    array_bytes: int = 0
    access_bytes: int = 8
    is_store: bool = False
    offset: int = 0
    array: str = ""
    known: bool = True  # False: where this array sits relative to the others is not known
    mode: str = "base_only"  # base_only | base_disp | sib_indexed | rip_relative
    atomic: bool = False
    text: str = ""
    index: int = 0  # instruction position in the loop

    def address(self, iteration: int) -> int:
        if not self.stride:
            return self.base + self.offset
        return self.base + self.offset + (iteration * self.stride) % max(self.array_bytes, abs(self.stride))


def streams_for(working_set_bytes: int, arrays: int = 1, stride: int = 8, access_bytes: int = None,
                stores=()) -> list:
    """`arrays` equal arrays walked together; `stores` lists the array numbers that are written."""
    size = max(LINE, working_set_bytes // arrays // LINE * LINE)
    return [Stream(base=(n + 1) << 32, stride=stride, array_bytes=size, access_bytes=access_bytes or min(stride, LINE),
                   is_store=n in stores, array=f"a{n}", index=n) for n in range(arrays)]


# ---- report -------------------------------------------------------------------

@dataclass
class CacheReport:
    iterations: int
    traffic: Traffic
    working_set_bytes: int
    page_bytes: int
    hit_rates: dict  # local hit rate of each level
    avg_load_latency_cycles: float  # with the stride prefetcher hiding predictable misses
    avg_demand_latency_cycles: float  # as if no miss were prefetched
    served_by: str  # where most L1 misses are served from: L1 | L2 | L3 | DRAM
    tlb: dict

    def per_iteration(self, name: str) -> float:
        return getattr(self.traffic, name) / self.iterations

    def to_dict(self) -> dict:
        return {"hit_rates": self.hit_rates, "served_by": self.served_by, "working_set_bytes": self.working_set_bytes,
                "avg_load_latency_cycles": self.avg_load_latency_cycles,
                "avg_demand_latency_cycles": self.avg_demand_latency_cycles,
                "dram_bytes_per_iter": self.per_iteration("dram_bytes"), "tlb": self.tlb}


def tlb_advisory(profile: dict, working_set_bytes: int, page_bytes: int = PAGE_4K) -> dict:
    entries = profile["memory"]["l2_tlb_entries"]
    reach = entries * page_bytes
    warning = None
    if working_set_bytes > reach:
        size = "4 KiB" if page_bytes == PAGE_4K else f"{page_bytes // 1024} KiB"
        warning = (f"TLB_REACH: {working_set_bytes / 2**20:.0f} MiB working set exceeds the {entries}-entry L2 TLB's "
                   f"{reach / 2**20:.0f} MiB reach with {size} pages")
        if page_bytes < PAGE_2M:
            warning += f"; use 2 MiB huge pages ({entries * PAGE_2M / 2**30:.0f} GiB reach)"
    return {"page_bytes": page_bytes, "l2_tlb_entries": entries, "reach_bytes": reach, "warning": warning}


def _report(profile, model, iterations, loads, working_set, page_bytes) -> CacheReport:
    traffic = model.traffic
    hits = traffic.line_hits
    lines = sum(hits.values()) or 1
    below_l1 = hits["L2"] + hits["SLC"] + hits["DRAM"]
    below_l2 = hits["SLC"] + hits["DRAM"]
    base = model.base_latency
    demand = base + sum(hits[level] / lines * max(0, model.latency[level] - base) for level in model.latency)
    served = "L1"
    if below_l1 / lines > 0.01:
        served = max(("L2", "SLC", "DRAM"), key=lambda level: hits[level]).replace("SLC", "L3")
    return CacheReport(
        iterations=iterations, traffic=traffic, working_set_bytes=working_set, page_bytes=page_bytes,
        hit_rates={"L1D": round(hits["L1"] / lines, 4),
                   "L2": round(hits["L2"] / below_l1, 4) if below_l1 else None,
                   "L3": round(hits["SLC"] / below_l2, 4) if below_l2 else None},
        avg_load_latency_cycles=round(base + (traffic.demand_latency / loads if loads else 0), 2),
        avg_demand_latency_cycles=round(demand, 2), served_by=served,
        tlb=tlb_advisory(profile, working_set, page_bytes))


def simulate(profile: dict, streams: list, pattern: str = "sequential", page_bytes: int = PAGE_4K,
             model: X86CacheModel = None) -> CacheReport:
    """One warm-up pass over the arrays, then one measured pass.

    pattern="random" visits the iterations in a shuffled order, which no prefetcher predicts.
    """
    if pattern not in ("sequential", "random"):
        raise ValueError("pattern must be 'sequential' or 'random'")
    if not streams:
        raise ValueError("no memory accesses to simulate")
    model = model or X86CacheModel(profile, page_bytes)
    moving = [s for s in streams if s.stride]
    period = max((math.ceil(s.array_bytes / abs(s.stride)) for s in moving), default=1)
    widest = max((abs(s.stride) for s in moving), default=LINE)
    # Iterations that stay on the same lines are not replayed; they are counted as L1 hits.
    step = 1 if pattern == "random" else max(1, LINE // widest)
    iterations = max(period, 64 * step)
    order = list(range(0, iterations, step))
    if pattern == "random":
        random.Random(0).shuffle(order)
    for measured in (False, True):
        if measured:
            model.reset_counts()
        for iteration in order:
            for site, stream in enumerate(streams):
                model.access(site, stream.address(iteration), stream.access_bytes, stream.is_store)
    skipped = iterations - len(order)
    model.traffic.accesses += skipped * len(streams)
    model.traffic.line_hits["L1"] += skipped * len(streams)
    loads = iterations * sum(not s.is_store for s in streams)
    arrays = {s.array or s.base: s.array_bytes for s in moving}
    return _report(profile, model, iterations, loads, sum(arrays.values()), page_bytes)


def simulate_trace(profile: dict, accesses: list, page_bytes: int = PAGE_4K, warm: bool = False,
                   model: X86CacheModel = None) -> CacheReport:
    """An explicit [(address, bytes, is_store), ...] trace; counts as one iteration."""
    model = model or X86CacheModel(profile, page_bytes)
    for measured in ([False, True] if warm else [True]):
        if measured:
            model.reset_counts()
        for address, size, is_store in accesses:
            model.access(0, address, size, is_store)
    touched = {address // LINE for address, _, _ in accesses}
    loads = sum(not is_store for _, _, is_store in accesses)
    return _report(profile, model, 1, loads, len(touched) * LINE, page_bytes)


# ---- streams from a compiled loop ---------------------------------------------

def _step(instruction, register: str):
    """Constant this instruction adds to `register`, or None if it does something else to it."""
    mnemonic, operands = instruction.mnemonic, instruction.operands
    if operands and operands[0].reg and uops_db.register(operands[0].reg)[0] == register:
        if mnemonic in ("inc", "dec") and len(operands) == 1:
            return 1 if mnemonic == "inc" else -1
        if mnemonic in ("add", "sub") and operands[1].kind == "IMM" and operands[1].value is not None:
            return operands[1].value if mnemonic == "add" else -operands[1].value
        mem = instruction.mem
        if (mnemonic == "lea" and mem.base and uops_db.register(mem.base)[0] == register
                and not mem.index and not mem.symbol):
            return mem.disp
    return None


def _spill_reload(instructions: list, load) -> bool:
    """A read of a stack slot the loop never writes: the same value every iteration."""
    def slot(i):
        return i.mem and i.mem.base == "rsp" and not i.mem.index

    return bool(slot(load)) and not any(i.is_store and slot(i) and i.mem.disp == load.mem.disp for i in instructions)


def _constant_pool(load) -> bool:
    """A rip-relative load reads a constant the compiler placed beside the code: the same every iteration."""
    return bool(load.mem) and load.mem.base == "rip"


def _from_loaded_data(instructions: list, position: int, register: str) -> bool:
    """Does `register`, as read at `position`, derive from a load the loop makes?"""
    seen, todo = set(), [(position, register)]
    while todo:
        position, register = todo.pop()
        for back in range(1, len(instructions) + 1):
            at = (position - back) % len(instructions)
            writer = instructions[at]
            if register in writer.writes:
                if at not in seen:
                    seen.add(at)
                    if writer.is_load and not _spill_reload(instructions, writer) and not _constant_pool(writer):
                        return True
                    todo += [(at, name) for name in list(writer.data_reads) + list(writer.addr_regs)]
                break
    return False


def _data_dependent(instructions: list) -> bool:
    return any(_from_loaded_data(instructions, position, uops_db.register(name)[0])
               for position, i in enumerate(instructions)
               if i.mem and i.mnemonic not in ("lea", "nop") and (i.is_load or i.is_store)
               for name in (i.mem.base, i.mem.index) if name and name != "rip")


def streams_from_loop(loop, working_set_bytes: int, arrays: dict = None) -> list:
    """Streams for a loop whose address registers only advance by constants.

    The working set is split evenly over the arrays, one per base register. `arrays` maps a base
    register to its address; without it the arrays' relative layout is marked unknown.
    """
    instructions = loop.instructions
    updates = {}  # register -> [(position, constant)], or None when it is not a simple counter

    def advance(register):
        if register not in updates:
            changes = []
            for position, instruction in enumerate(instructions):
                if register in instruction.writes:
                    step = _step(instruction, register)
                    if step is None:
                        kind = TraceUnknown if _data_dependent(instructions) else AddressUnderivable
                        raise kind(f"{register} is loaded or computed in the loop: {instruction.text}")
                    changes.append((position, step))
            updates[register] = changes
        return updates[register]

    found = []
    for position, instruction in enumerate(instructions):
        mem = instruction.mem
        if not mem or instruction.mnemonic in ("lea", "nop") or not (instruction.is_load or instruction.is_store):
            continue
        stride, offset, terms = 0, mem.disp, []
        for name, scale in ((mem.base, 1), (mem.index, mem.scale)):
            if not name or name == "rip":
                continue
            family = uops_db.register(name)[0]
            changes = advance(family)
            stride += scale * sum(step for _, step in changes)
            offset += scale * sum(step for at, step in changes if at < position)
            terms.append(family)
        if mem.base == "rip" or not terms:
            array = f"static:{mem.symbol}"
        else:
            array = terms[0]
        found.append((position, instruction, array, stride, offset))

    moving = sorted({array for _, _, array, stride, _ in found if stride}, key=str)
    size = max(LINE, working_set_bytes // max(1, len(moving)) // LINE * LINE)
    names = sorted({array for _, _, array, _, _ in found}, key=str)
    bases = {array: (number + 1) << 32 for number, array in enumerate(names)}
    bases.update(arrays or {})
    streams = []
    for position, instruction, array, stride, offset in found:
        common = dict(base=bases[array], stride=stride, array_bytes=size if stride else 0, offset=offset,
                      access_bytes=(instruction.mem.width or 64) // 8, array=array,
                      known=bool(arrays) and array in arrays, mode=instruction.mem.mode,
                      atomic="lock" in instruction.prefixes or instruction.mnemonic == "xchg",
                      text=instruction.text, index=position)
        if instruction.is_load:
            streams.append(Stream(is_store=False, **common))
        if instruction.is_store:
            streams.append(Stream(is_store=True, **common))
    return streams
