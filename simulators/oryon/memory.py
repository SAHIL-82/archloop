"""Oryon's data side: L1D, inclusive cluster L2, victim SLC, DRAM, two TLB levels, a stride prefetcher
and store-to-load forwarding. One core only.

It plugs into the shared oracle (`engine.memory.CacheHierarchyOracle`), which warms the hierarchy,
measures a pass and serves the simulator with bandwidth queues.
"""
from collections import deque
from dataclasses import dataclass

from simulators.engine import model
from simulators.engine.memory import CacheHierarchyOracle, SetAssociative, Traffic

_DEPTH = {"L1": 0, "L2": 1, "SLC": 2, "DRAM": 3}
_MISS_CAUSE = {"L2": "L1D_MISS_L2", "SLC": "L2_MISS_SLC", "DRAM": "DRAM_MISS"}


@dataclass
class OryonTraffic(Traffic):
    conflict_misses: int = 0  # L1 misses a fully associative cache of the same size would have hit


def l2_latency_cycles(profile: dict, working_set_bytes: int) -> int:
    """Piecewise NUCA latency: flat, a linear ramp, then flat."""
    ramp = profile["oryon_ext"]["memory"]["l2_latency_ramp"]
    low, high = ramp["low_kib"] * 1024, ramp["high_kib"] * 1024
    share = min(1.0, max(0.0, (working_set_bytes - low) / (high - low)))
    return round(ramp["low_cycles"] + share * (ramp["high_cycles"] - ramp["low_cycles"]))


class OryonCacheModel:
    def __init__(self, profile: dict, working_set_bytes: int, large_pages: bool = False,
                 contiguous_pages: bool = False):
        memory, h, ext = profile["memory"], profile["memory"]["hierarchy"], profile["oryon_ext"]["memory"]
        self.h, self.ext = h, ext
        self.line = memory["l1d"]["line_bytes"]
        ghz = profile["clock"]["peak_ghz"]

        def cache(level, ways):
            return SetAssociative(level["size_kib"] * 1024 // (self.line * ways), ways)

        self.l1 = cache(memory["l1d"], memory["l1d"]["ways"])
        self.shadow = SetAssociative(1, memory["l1d"]["size_kib"] * 1024 // self.line)
        self.l2 = cache(memory["l2"], h["l2_ways"])
        self.slc = cache(memory["l3_or_slc"], h["slc_ways"])
        self.page = ext["large_page_kib"] * 1024 if large_pages else memory["page_size_kb"] * 1024
        self.coalesce = ext["l2_tlb_coalesce"] if contiguous_pages and not large_pages else 1
        self.dtlb = SetAssociative(memory["l1_dtlb_entries"] // ext["l1_dtlb_ways"], ext["l1_dtlb_ways"])
        self.stlb = SetAssociative(memory["l2_tlb_entries"] // ext["l2_tlb_ways"], ext["l2_tlb_ways"])
        # SLC and DRAM latencies are fixed in nanoseconds; L2 is in core cycles.
        self.latency = {"L2": l2_latency_cycles(profile, working_set_bytes),
                        "SLC": round(h["slc_latency_ns"] * ghz), "DRAM": round(h["dram_latency_ns"] * ghz)}
        self.bytes_per_cycle = {
            "l2": h["l2_bytes_per_cycle"], "slc": h["slc_bytes_per_cycle"],
            "dram": h["dram_efficiency"] * memory["dram_bandwidth_gbs"] / ghz,
            "walk": ext["page_walkers"] / h["page_walk_cycles"],  # walks per cycle
        }
        table = memory["load_to_use_cycles"]
        self.base_latency, self.table = table["ptr_chase"], table
        self.streams = {}  # site -> (last line, stride)
        self.traffic = OryonTraffic()

    def reset_counts(self):
        self.traffic = OryonTraffic()

    def _evict_from_l2(self, victim):
        """Inclusive L2: the line leaves L1 too, then moves to the victim SLC."""
        if victim is None:
            return []
        line, dirty = victim
        dirty = bool(self.l1.remove(line)) or dirty
        self.shadow.remove(line)
        spilled = self.slc.insert(line, dirty)
        if spilled and spilled[1]:
            self.traffic.dram_write_bytes += self.line
            return [("dram", self.line)]
        return []

    def _fill(self, line: int, is_store: bool):
        """Serve one line. Returns (level, link transfers, was a conflict miss)."""
        if self.l1.touch(line, is_store):
            self.shadow.insert(line)
            return "L1", [], False
        traffic = self.traffic
        conflict = line in self.shadow
        self.shadow.insert(line)
        transfers = [("l2", self.line)]
        if self.l2.touch(line):
            level = "L2"
        else:
            dirty = self.slc.remove(line)
            if dirty is not None:
                level = "SLC"
                traffic.slc_bytes += self.line
                transfers.append(("slc", self.line))
            else:
                level, dirty = "DRAM", False
                traffic.dram_read_bytes += self.line
                transfers.append(("dram", self.line))
            transfers += self._evict_from_l2(self.l2.insert(line, dirty))
        traffic.l2_bytes += self.line
        victim = self.l1.insert(line, is_store)
        if victim and victim[1]:  # dirty write-back; inclusion keeps the line in L2
            traffic.l2_bytes += self.line
            transfers.append(("l2", self.line))
            self.l2.touch(victim[0], True)
        return level, transfers, conflict

    def _translate(self, page: int):
        """(extra cycles, page walks)."""
        if self.dtlb.touch(page):
            return 0, 0
        self.dtlb.insert(page)
        self.traffic.dtlb_misses += 1
        entry = page // self.coalesce
        if self.stlb.touch(entry):
            return self.h["tlb_l2_hit_cycles"], 0
        self.stlb.insert(entry)
        self.traffic.page_walks += 1
        return self.h["page_walk_cycles"], 1

    def access(self, site, address: int, size: int, is_store: bool):
        """Returns (deepest level, extra latency, causes, transfers, lines touched)."""
        traffic = self.traffic
        traffic.accesses += 1
        size = max(size, 1)
        end = address + size - 1
        causes, transfers = [], []

        extra, walks = self._translate(address // self.page)
        if end // self.page != address // self.page:
            more, again = self._translate(end // self.page)
            extra, walks = extra + more + self.h["page_cross_penalty"], walks + again
        if extra:
            causes.append("L1_DTLB_MISS")
        transfers += [("walk", 1)] * walks

        first, last = address // self.line, end // self.line
        straddles = first != last or (size <= 8 and address // 8 != end // 8)
        if straddles and not is_store:
            use = self.table["simd" if size >= 16 else "alu"]
            extra += max(0, self.ext["boundary_load_cycles"] - use)

        level, conflicts, lines = "L1", 0, range(first, last + 1)
        for line in lines:
            found, moved, conflict = self._fill(line, is_store)
            traffic.line_hits[found] += 1
            conflicts += conflict
            transfers += moved
            if _DEPTH[found] > _DEPTH[level]:
                level = found
        traffic.conflict_misses += conflicts

        if level != "L1":
            previous, stride = self.streams.get(site, (None, 0))
            delta = 0 if previous is None else first - previous
            self.streams[site] = (first, delta)
            if delta and delta == stride and not conflicts:
                traffic.prefetched_misses += 1  # the stride prefetcher hid the latency
            else:
                extra += max(0, self.latency[level] - self.base_latency)
                causes.append(_MISS_CAUSE[level])
                traffic.demand_by_level[level] += 1
                if conflicts:
                    causes.append("L1D_CONFLICT_MISS")

        if not is_store:
            traffic.demand_latency += extra
            entry = traffic.site_latency.setdefault(site, [0, 0])
            entry[0] += extra
            entry[1] += 1
        return level, extra, tuple(causes), transfers, lines


class OryonOracle(CacheHierarchyOracle):
    def __init__(self, profile: dict, trace, working_set_bytes: int, large_pages: bool = False,
                 contiguous_pages: bool = False):
        self.model_class = lambda p: OryonCacheModel(p, working_set_bytes, large_pages, contiguous_pages)
        super().__init__(profile, trace)


class OryonStoreQueue:
    """Store-to-load forwarding. Same interface as `engine.model.StoreQueue`, Oryon's rules."""

    def __init__(self, trace, profile: dict):
        self.trace, self.profile = trace, profile
        rules = profile["memory"]["stlf_rules"]
        self.forward = rules["single_overlap_cycles"]
        self.penalties = {"STLF_64B_FAIL": rules["multi_store_cross_64b_fail_cycles"],
                          "STLF_MERGE_FAIL": profile["oryon_ext"]["memory"]["stlf_merge_cycles"]}
        self.recent = deque(maxlen=profile["ooo"]["store_queue"])  # (tag, address, bytes), oldest first

    def fail_cycles(self, cause: str) -> int:
        return self.penalties[cause]

    def _latency(self, address: int, size: int, sources: list, covered: bool):
        """(store issue to load data cycles, stall cause or None)."""
        spans = [(address, size)] + [(start, length) for _, start, length in sources]
        if any(start // 64 != (start + length - 1) // 64 for start, length in spans):
            cause = "STLF_64B_FAIL"
        elif covered and (len(sources) == 1 or len(sources) == 2 and size == 8 and address % 4 == 0):
            return self.forward, None
        else:
            cause = "STLF_MERGE_FAIL"
        return self.penalties[cause], cause

    def rename(self, uop, tag, iteration: int) -> list:
        """Returns [(store tag, issue-to-issue cycles, stall cause)] for a load; records a store."""
        if self.trace is None or not (uop.is_load or uop.is_store):
            return []
        address = self.trace.address(uop.index, iteration)
        if uop.is_store:
            self.recent.append((tag, address, uop.write_bytes))
            return []
        wanted = set(range(address, address + uop.read_bytes))
        sources = []
        for store in reversed(self.recent):
            hit = wanted.intersection(range(store[1], store[1] + store[2]))
            if hit:
                sources.append(store)
                wanted -= hit
                if not wanted:
                    break
        if not sources:
            return []
        latency, cause = self._latency(address, uop.read_bytes, sources, not wanted)
        weight = max(0, latency - model.completion_latency(uop, self.profile))
        return [(store[0], weight, cause) for store in sources]
