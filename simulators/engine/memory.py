"""Memory hierarchy models behind the MemoryOracle hook.

IdealL1Oracle: every access hits L1 (isolated in-core timing).
CacheHierarchyOracle: set-associative L1D and L2, exclusive victim SLC, DRAM with a
bandwidth ceiling, two TLB levels and a stride prefetcher, all driven by the profile.
Single core only: no coherence traffic and no contention from other agents.
"""
from dataclasses import dataclass, field
from typing import Protocol


@dataclass(frozen=True)
class MemoryAccess:
    extra_latency: int  # cycles beyond the profile's L1 load-to-use latency
    level: str
    causes: tuple = ()
    queue_delay: int = 0  # the part of extra_latency spent waiting for bandwidth


class MemoryOracle(Protocol):
    def access(self, *, static_index: int, iteration: int, bytes: int, is_store: bool, cycle: int) -> MemoryAccess:
        """Called once, when a load or store issues."""


class IdealL1Oracle:
    """Every access hits L1."""

    def access(self, *, static_index: int, iteration: int, bytes: int, is_store: bool, cycle: int) -> MemoryAccess:
        return MemoryAccess(0, "L1")


# ---- functional model ---------------------------------------------------------

class SetAssociative:
    """LRU cache of line numbers. Each set is a dict ordered oldest-first: line -> dirty."""

    def __init__(self, sets: int, ways: int):
        self.ways = ways
        self.sets = [{} for _ in range(sets)]

    def touch(self, line: int, dirty: bool = False) -> bool:
        entries = self.sets[line % len(self.sets)]
        if line not in entries:
            return False
        entries[line] = entries.pop(line) or dirty
        return True

    def insert(self, line: int, dirty: bool = False):
        """Returns the evicted (line, dirty), or None."""
        entries = self.sets[line % len(self.sets)]
        if line in entries:
            entries[line] = entries.pop(line) or dirty
            return None
        victim = None
        if len(entries) >= self.ways:
            oldest = next(iter(entries))
            victim = (oldest, entries.pop(oldest))
        entries[line] = dirty
        return victim

    def remove(self, line: int):
        """Returns the line's dirty bit, or None if it was not present."""
        return self.sets[line % len(self.sets)].pop(line, None)

    def __contains__(self, line):
        return line in self.sets[line % len(self.sets)]


@dataclass
class Traffic:
    """Counts since the last reset."""
    accesses: int = 0
    line_hits: dict = field(default_factory=lambda: {"L1": 0, "L2": 0, "SLC": 0, "DRAM": 0})
    l2_bytes: int = 0  # across the L1<->L2 link
    slc_bytes: int = 0  # read from the SLC
    dram_read_bytes: int = 0
    dram_write_bytes: int = 0
    dtlb_misses: int = 0
    page_walks: int = 0
    prefetched_misses: int = 0
    demand_latency: int = 0  # summed extra cycles of loads
    demand_by_level: dict = field(default_factory=lambda: {"L1": 0, "L2": 0, "SLC": 0, "DRAM": 0})
    site_latency: dict = field(default_factory=dict)  # site -> [extra cycles, accesses]

    @property
    def dram_bytes(self):
        return self.dram_read_bytes + self.dram_write_bytes

    @property
    def l1_hit_rate(self):
        total = sum(self.line_hits.values())
        return self.line_hits["L1"] / total if total else 1.0


_DEPTH = {"L1": 0, "L2": 1, "SLC": 2, "DRAM": 3}
_MISS_CAUSE = {"L2": "L1D_MISS_L2", "SLC": "L2_MISS_SLC", "DRAM": "DRAM_MISS"}


class CacheModel:
    def __init__(self, profile: dict):
        memory = profile["memory"]
        h = memory.get("hierarchy")
        if h is None:
            raise ValueError(f"{profile['id']} has no memory.hierarchy block")
        self.h = h
        self.l1_line = memory["l1d"]["line_bytes"]
        self.l2_line = memory["l2"]["line_bytes"]
        self.page = memory["page_size_kb"] * 1024
        ghz = profile["clock"]["peak_ghz"]

        def cache(level, ways):
            return SetAssociative(level["size_kib"] * 1024 // (level["line_bytes"] * ways), ways)

        self.l1 = cache(memory["l1d"], memory["l1d"]["ways"])
        self.l2 = cache(memory["l2"], h["l2_ways"])
        self.slc = cache(memory["l3_or_slc"], h["slc_ways"])
        self.dtlb = SetAssociative(1, memory["l1_dtlb_entries"])
        self.stlb = SetAssociative(1, memory["l2_tlb_entries"])
        self.latency = {"L2": h["l2_latency_cycles"], "SLC": round(h["slc_latency_ns"] * ghz),
                        "DRAM": round(h["dram_latency_ns"] * ghz)}
        self.bytes_per_cycle = {"l2": h["l2_bytes_per_cycle"], "slc": h["slc_bytes_per_cycle"],
                                "dram": h["dram_efficiency"] * memory["dram_bandwidth_gbs"] / ghz}
        # Level latencies are totals for a pointer chase, so the extra is measured from its L1 latency.
        self.base_latency = memory["load_to_use_cycles"]["ptr_chase"]
        self.streams = {}  # site -> (last line, stride)
        self.traffic = Traffic()

    def reset_counts(self):
        self.traffic = Traffic()

    def _evict_from_l2(self, victim):
        """L2 victims go to the SLC; dirty SLC victims go to DRAM."""
        if victim is None:
            return []
        spilled = self.slc.insert(*victim)
        if spilled and spilled[1]:
            self.traffic.dram_write_bytes += self.l2_line
            return [("dram", self.l2_line)]
        return []

    def _fill(self, line: int, is_store: bool):
        """Serve one L1 line. Returns (level, link transfers)."""
        if self.l1.touch(line, is_store):
            return "L1", []
        traffic = self.traffic
        wide = line * self.l1_line // self.l2_line
        transfers = [("l2", self.l1_line)]
        if self.l2.touch(wide):
            level = "L2"
        else:
            dirty = self.slc.remove(wide)  # exclusive: a hit moves the line back to L2
            if dirty is not None:
                level = "SLC"
                traffic.slc_bytes += self.l2_line
                transfers.append(("slc", self.l2_line))
            else:
                level, dirty = "DRAM", False
                traffic.dram_read_bytes += self.l2_line
                transfers.append(("dram", self.l2_line))
            transfers += self._evict_from_l2(self.l2.insert(wide, dirty))
        traffic.l2_bytes += self.l1_line

        victim = self.l1.insert(line, is_store)
        if victim and victim[1]:  # dirty L1 line written back to L2
            traffic.l2_bytes += self.l1_line
            transfers.append(("l2", self.l1_line))
            back = victim[0] * self.l1_line // self.l2_line
            if not self.l2.touch(back, True):
                self.slc.remove(back)
                transfers += self._evict_from_l2(self.l2.insert(back, True))
        return level, transfers

    def _translate(self, page: int) -> int:
        if self.dtlb.touch(page):
            return 0
        self.dtlb.insert(page)
        self.traffic.dtlb_misses += 1
        if self.stlb.touch(page):
            return self.h["tlb_l2_hit_cycles"]
        self.stlb.insert(page)
        self.traffic.page_walks += 1
        return self.h["tlb_l2_hit_cycles"] + self.h["page_walk_cycles"]

    def access(self, site, address: int, size: int, is_store: bool):
        """Returns (deepest level, extra latency, causes, transfers, L1 lines touched)."""
        traffic = self.traffic
        traffic.accesses += 1
        size = max(size, 1)
        end = address + size - 1
        causes = []

        extra = self._translate(address // self.page)
        if end // self.page != address // self.page:
            extra += self._translate(end // self.page) + self.h["page_cross_penalty"]
            causes.append("PAGE_16K_CROSS")
        if traffic.dtlb_misses and extra:
            causes.append("L1_DTLB_MISS")

        first, last = address // self.l1_line, end // self.l1_line
        if first != last or address % min(size, 16):
            extra += self.h["unaligned_penalty"]

        level, transfers, lines = "L1", [], range(first, last + 1)
        for line in lines:
            found, moved = self._fill(line, is_store)
            traffic.line_hits[found] += 1
            transfers += moved
            if _DEPTH[found] > _DEPTH[level]:
                level = found

        if level != "L1":
            previous, stride = self.streams.get(site, (None, 0))
            delta = 0 if previous is None else first - previous
            self.streams[site] = (first, delta)
            if delta and delta == stride:
                traffic.prefetched_misses += 1  # the stream prefetcher hid the latency
            else:
                extra += max(0, self.latency[level] - self.base_latency)
                causes.append(_MISS_CAUSE[level])
                traffic.demand_by_level[level] += 1

        if not is_store:
            traffic.demand_latency += extra
            entry = traffic.site_latency.setdefault(site, [0, 0])
            entry[0] += extra
            entry[1] += 1
        return level, extra, tuple(causes), transfers, lines


# ---- oracle -----------------------------------------------------------------

@dataclass
class MemoryStats:
    """Steady-state traffic per loop iteration."""
    iterations: int
    traffic: Traffic

    def per_iteration(self, name: str) -> float:
        return getattr(self.traffic, name) / self.iterations

    def extra_latency(self, site) -> float:
        total, count = self.traffic.site_latency.get(site, (0, 0))
        return total / count if count else 0.0


class CacheHierarchyOracle:
    """Warms the hierarchy on one pass of the address trace, measures a second, then serves the simulator."""

    model_class = CacheModel  # a processor with a different hierarchy overrides this

    def __init__(self, profile: dict, trace):
        self.trace = trace
        self.model = self.model_class(profile)
        self.l1_latency = profile["memory"]["load_to_use_cycles"]["alu"]
        repeats = -(-64 // trace.period)
        iterations = trace.period * repeats
        for measured in (False, True):
            if measured:
                self.model.reset_counts()
            self._replay(iterations)
        self.stats = MemoryStats(iterations, self.model.traffic)
        # The simulator starts where the pattern wraps. Run on a little first so that the
        # prefetcher has locked on again, or the opening misses would look random.
        self._lead = 64 * trace.line_step
        self.model.reset_counts()
        for iteration in range(self._lead):
            for site, size, is_store in trace.sites:
                self.model.access(site, trace.address(site, iteration), size, is_store)
        self.model.reset_counts()
        # Enough iterations for the measuring window to cover many cache lines.
        self.default_iterations = min(1024, 96 * trace.line_step)
        self._free_at = {}  # link -> cycle its queue drains
        self._arrives = {}  # L1 line -> cycle its data lands

    def _replay(self, iterations):
        access, address, sites = self.model.access, self.trace.address, self.trace.sites
        step = self.trace.line_step
        visited = range(0, iterations, step)
        for iteration in visited:
            for site, size, is_store in sites:
                access(site, address(site, iteration), size, is_store)
        # Skipped iterations re-touch lines already in L1: count them as hits.
        skipped, traffic = iterations - len(visited), self.model.traffic
        if skipped:
            traffic.accesses += skipped * len(sites)
            traffic.line_hits["L1"] += skipped * len(sites)
            for site, _, is_store in sites:
                if not is_store:
                    traffic.site_latency[site][1] += skipped

    def access(self, *, static_index: int, iteration: int, bytes: int, is_store: bool, cycle: int) -> MemoryAccess:
        where = self.trace.address(static_index, iteration + self._lead)
        level, extra, causes, transfers, lines = self.model.access(static_index, where, bytes, is_store)
        ready, queued = cycle + extra, 0
        for link, size in transfers:
            done = max(cycle, self._free_at.get(link, 0)) + size / self.model.bytes_per_cycle[link]
            self._free_at[link] = done
            queued = max(queued, int(done - cycle - size / self.model.bytes_per_cycle[link]))
            ready = max(ready, done + extra - self.l1_latency)  # queueing behind the bandwidth ceiling
        for line in lines:
            if transfers:
                self._arrives[line] = ready
            ready = max(ready, self._arrives.get(line, 0))
        extra_total = max(0, int(round(ready - cycle)))
        # A prefetched line that is still in the bandwidth queue stalls the load on that level too.
        if level in _MISS_CAUSE and extra_total and _MISS_CAUSE[level] not in causes:
            causes += (_MISS_CAUSE[level],)
        return MemoryAccess(extra_total, level, causes, queued)
