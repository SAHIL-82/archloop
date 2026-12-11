"""Oryon's back end for `ooo_sim`: instruction timings, cracking and the per-pipe reservation stations.

A uop is steered to one pipe queue at dispatch and leaves it at issue. Stores also take a store-data
port, and cross-domain moves also take the paired integer or vector pipe. Load and store queue entries
are held until retire by `ooo_sim` itself. Data accesses are ideal L1 hits.
"""
import math
import re
from collections import Counter
from dataclasses import replace

from simulators.oryon import schedule
from simulators.oryon.memory import OryonStoreQueue

_STRUCTURE = re.compile(r"^(LD|ST)[1-4](One|Two|Three|Four|Rv|i\d)")
_PIPE = re.compile(r"^ORYONP(\d+)")


class OryonBackEnd:
    lsq_causes = ("LDQ_FULL", "STQ_FULL")
    event_iterations = 96  # iterations whose events are recorded

    def __init__(self, profile: dict):
        spec = profile["oryon_ext"]["backend"]
        index = {p["id"]: p["index"] for p in profile["ports"]}
        self.issue_width = spec["issue_width"]
        self.pools = {pool["name"]: pool for pool in spec["pools"]}
        self.pool_of = {index[p]: pool["name"] for pool in spec["pools"] for p in pool["pipes"]}
        self.load_pipes = tuple(index[p] for p in self.pools["lsu"]["pipes"])
        self.store_data = tuple(index[p] for p in spec["store_data_ports"])
        self.paired = {name: {index[a]: index[b] for a, b in pairs} for name, pairs in spec["paired_ports"].items()}
        self.profile = profile
        self.info = {}  # static uop index -> (needs a store-data port, partner map or None)
        self.origin = {}  # static uop index -> (uncracked uop index, byte offset into its access)
        self.occupancy, self.steered, self.queue = Counter(), Counter(), {}  # queue: seq -> pipe
        self.peak = Counter()  # pool name, "ldq" or "stq" -> most entries held

    # ---- decode: timings and cracking ---------------------------------------

    def _ports(self, resource: str):
        """(queue pipes, partner map) for an LLVM resource group."""
        if resource in ("ORYONLD", "ORYONST"):
            return self.load_pipes, None
        if resource in self.paired:
            return tuple(self.paired[resource]), self.paired[resource]
        members = schedule.table()["groups"][resource]["members"]
        return tuple(int(_PIPE.match(m)[1]) for m in members), None

    def expand(self, static: list) -> list:
        out = []
        for uop in static:
            offset = 0
            for part, needs_data, partner in self._crack(uop):
                part.index = len(out)
                self.info[part.index] = (needs_data, partner)
                # an atomic's load and store parts touch the same bytes; structure parts follow on
                self.origin[part.index] = (uop.index, 0 if uop.is_load and uop.is_store else offset)
                offset += part.read_bytes + part.write_bytes
                out.append(part)
        return out

    def store_queue(self, trace, profile: dict):
        return OryonStoreQueue(trace, profile)

    def _crack(self, uop):
        """[(uop, needs a store-data port, partner map)] for one engine uop."""
        if uop.eliminated or not uop.slots:  # rename-only, or the base-register writeback ALU
            return [(replace(uop), False, None)]
        timings = [schedule.timing(i) for i in uop.instructions]
        last = timings[-1]
        if last is None:  # not covered: keep the profile class's ports and timing
            memory = uop.is_load or uop.is_store  # the class's store ports have no queue: use an address pipe
            return [(replace(uop, ports=self.load_pipes if memory else uop.ports), uop.is_store, None)]
        latency = max(t.latency for t in timings if t is not None)
        busy = max(t.busy for t in timings if t is not None)
        if not last.resources:
            return [(replace(uop, ports=(), latency=latency), False, None)]
        if _STRUCTURE.match(last.opcode):
            return self._crack_structure(uop, last)
        if len(last.resources) == 2 and uop.is_load and uop.is_store:
            return self._crack_atomic(uop, latency)

        # One part per resource group; any further uops only occupy rename and ROB slots.
        parts = [self._part(uop, ports=(), srcs=[]) for _ in range(last.uops - len(last.resources))]
        flags = [(False, None)] * len(parts)
        for resource in last.resources:
            ports, partner = self._ports(resource)
            parts.append(self._part(uop, ports=ports, port_cycles=busy, latency=latency))
            flags.append((resource == "ORYONST" and uop.is_store, partner))
        return self._finish(uop, parts, flags, len(last.resources))

    def _crack_structure(self, uop, timing):
        """Every uop takes an address pipe; one per 16 bytes moved also takes a queue entry.

        Assumption: LLVM gives the uop count and the load/store group, not where the (de)interleaving
        runs. If the hardware shuffles on the vector pipes, the SoA gain over LD3/LD4/ST3/ST4 is
        overstated here.
        """
        size = uop.read_bytes or uop.write_bytes
        accesses = min(timing.uops, max(1, math.ceil(size / 16)))
        parts, flags = [], []
        for k in range(timing.uops):
            moved = size // accesses + (size % accesses if k == 0 else 0) if k < accesses else 0
            load, store = uop.is_load and k < accesses, uop.is_store and k < accesses
            parts.append(self._part(uop, ports=self.load_pipes, port_cycles=1, latency=timing.latency,
                                    is_load=load, is_store=store,
                                    read_bytes=moved if load else 0, write_bytes=moved if store else 0))
            flags.append((store, None))
        return self._finish(uop, parts, flags, len(parts), keep_access=True)

    def _crack_atomic(self, uop, latency):
        common = dict(ports=self.load_pipes, port_cycles=1)
        load = self._part(uop, latency=latency, is_store=False, write_bytes=0, **common)
        store = self._part(uop, latency=latency, is_load=False, read_bytes=0, **common)
        return self._finish(uop, [load, store], [(False, None), (True, None)], 2, keep_access=True)

    @staticmethod
    def _part(uop, **changes):
        return replace(uop, dsts=[], slots=1, is_branch=False, **changes)

    @staticmethod
    def _finish(uop, parts, flags, ported, keep_access=False):
        """The last part carries the results and waits for the other ported parts."""
        parts[-1].dsts, parts[-1].is_branch, parts[-1].after = uop.dsts, uop.is_branch, ported - 1
        for part in parts[1:]:
            part.cracked = True  # fetched with the first part
        if not keep_access:  # a single access that LLVM splits into several uops
            for part in parts[:-1]:
                part.is_load = part.is_store = False
                part.read_bytes = part.write_bytes = 0
        return [(part, *flag) for part, flag in zip(parts, flags)]

    # ---- reservation stations -----------------------------------------------

    def _free_pipes(self, uop):
        return [p for p in uop.ports if self.occupancy[p] < self.pools[self.pool_of[p]]["entries_per_pipe"]]

    def blocker(self, uop):
        if uop.eliminated or not uop.ports or self._free_pipes(uop):
            return None
        return self.pools[self.pool_of[uop.ports[0]]]["stall"]

    def dispatched(self, dyn, resources) -> None:
        self.peak["ldq"] = max(self.peak["ldq"], resources.loads)
        self.peak["stq"] = max(self.peak["stq"], resources.stores)
        uop = dyn.uop
        if uop.eliminated or not uop.ports:
            return
        pipe = min(self._free_pipes(uop), key=lambda p: (self.occupancy[p], self.steered[p], p))
        self.queue[dyn.seq] = pipe
        self.occupancy[pipe] += 1
        self.steered[pipe] += 1
        pool = self.pool_of[pipe]
        held = sum(n for p, n in self.occupancy.items() if self.pool_of[p] == pool)
        self.peak[pool] = max(self.peak[pool], held)

    # ---- issue --------------------------------------------------------------

    def select(self, dyn, cycle: int, free_at: list, issued: int):
        """([(port, busy cycles)], None) if the uop can issue now, else (None, stall cause)."""
        if issued >= self.issue_width:
            return None, "ISSUE_WIDTH"
        pipe = self.queue[dyn.seq]
        needs_data, partner = self.info[dyn.uop.index]
        busy = max(1, dyn.uop.port_cycles)
        ports = [(pipe, busy)]
        if partner:
            ports.append((partner[pipe], busy))
        if any(free_at[p] > cycle for p, _ in ports):
            return None, "PORT_CONTENTION"
        if needs_data:
            port = next((p for p in self.store_data if free_at[p] <= cycle), None)
            if port is None:
                return None, "PORT_CONTENTION"
            ports.append((port, 1))
        return ports, None

    def issued(self, dyn) -> None:
        self.occupancy[self.queue.pop(dyn.seq)] -= 1
