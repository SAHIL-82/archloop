"""Semantics shared by the analytical and cycle-level layers.

A Uop is an instruction or a macro-fused pair. A load/store with address writeback
adds a second uop for the base update: it needs an ALU but no dispatch slot of its
own, and depends only on the address registers, never on the data. Dependency edge
weights are "producer issue -> earliest consumer issue".
"""
from collections import deque
from dataclasses import dataclass, field


class UnmodeledInstruction(ValueError):
    """The loop contains something the engine cannot time honestly."""


ARCH_REGISTERS = {"aarch64": {"int": 32, "fp": 32, "flags": 1}, "x86_64": {"int": 16, "fp": 32, "flags": 1}}


def reg_file(reg: str) -> str:
    if reg == "nzcv":
        return "flags"
    return "fp" if reg.startswith("v") else "int"


@dataclass
class Uop:
    index: int  # position in the loop body, in uops
    instructions: list
    pc: int
    klass: str
    ports: tuple  # eligible port indices
    port_cycles: int  # how long one port stays busy (>1 means several issue slots)
    latency: int
    eliminated: str = None
    srcs: list = field(default_factory=list)
    dsts: list = field(default_factory=list)
    is_load: bool = False
    is_store: bool = False
    is_branch: bool = False
    read_bytes: int = 0
    write_bytes: int = 0
    slots: int = 1  # dispatch slots; 0 for a writeback uop
    cracked: bool = False  # a further uop of a cracked instruction; costs no fetch slot
    after: int = 0  # cracked parts just before this one that must issue first

    @property
    def text(self) -> str:
        text = " + ".join(" ".join(i.raw_line.split(";")[0].split()) for i in self.instructions)
        return text if self.slots else f"writeback: {text}"

    @property
    def rename_entries(self) -> int:
        return 0 if self.eliminated else sum(r != "nzcv" for r in self.dsts)


def _class_timing(profile, instruction):
    timing = profile["instruction_classes"].get(instruction.instruction_class)
    if timing is None:
        raise UnmodeledInstruction(f"no timing for: {instruction.raw_line.strip()}")
    return timing


def _eligible_ports(profile, instruction, timing):
    names = set(timing["ports"])
    ports = [p for p in profile["ports"] if p["id"] in names]
    # Flag-writing integer ops are restricted to ports that can write flags, where the profile says which.
    if instruction.is_flag_setter and instruction.instruction_class.startswith("int_alu"):
        ports = [p for p in ports if "flags" in p["capabilities"]] or ports
    return tuple(p["index"] for p in ports)


def build_uops(instructions: list, profile: dict) -> list:
    uops, k = [], 0
    while k < len(instructions):
        first = instructions[k]
        pair = [first]
        if (first.fusion_group is not None and k + 1 < len(instructions)
                and instructions[k + 1].fusion_group == first.fusion_group):
            pair.append(instructions[k + 1])
        if any(i.mnemonic in ("bl", "blr") for i in pair):
            raise UnmodeledInstruction(f"function call inside the loop: {first.raw_line.strip()}")

        last = pair[-1]  # a fused pair executes on the second half's ports (e.g. the branch ports)
        eliminated = first.zero_cycle if len(pair) == 1 else None
        timing = None if eliminated else _class_timing(profile, last)
        port_cycles, latency, ports = 0, 0, ()
        if not eliminated and timing["ports"]:
            ports = _eligible_ports(profile, last, timing)
            for i in pair:
                t = _class_timing(profile, i)
                rate = t["rthroughput"]
                port_cycles = max(port_cycles, max(1, round(rate * len(t["ports"]))) if rate else 1)
                latency = max(latency, t["latency"])
        srcs, dsts = [], []
        for i in pair:
            srcs += [r for r in i.src_regs if r not in dsts]  # drop the pair's internal forwarding
            dsts += [r for r in i.dst_regs if r not in dsts]
        writeback = first.writeback_reg
        if writeback:
            dsts.remove(writeback)
        # The half that touches memory; in Oryon's ADRP+LDR it is the second one.
        memory = next((i for i in pair if i.is_load or i.is_store), first)
        uops.append(Uop(
            index=len(uops), instructions=pair, pc=4 * k, klass=last.instruction_class, ports=ports,
            port_cycles=port_cycles, latency=latency, eliminated=eliminated,
            srcs=list(dict.fromkeys(srcs)), dsts=dsts,
            is_load=memory.is_load, is_store=memory.is_store, is_branch=any(i.is_branch for i in pair),
            read_bytes=memory.access_bytes if memory.is_load else 0,
            write_bytes=memory.access_bytes if memory.is_store else 0,
        ))
        if writeback:
            alu = profile["instruction_classes"]["int_alu"]
            uops.append(Uop(
                index=len(uops), instructions=pair, pc=4 * k, klass="int_alu",
                ports=_eligible_ports(profile, first, alu), port_cycles=1, latency=alu["latency"],
                srcs=list(first.address_regs), dsts=[writeback], slots=0,
            ))
        k += len(pair)
    return uops


def result_latency(producer: Uop, reg: str, consumer: Uop, consumer_reg: str, profile: dict) -> int:
    """Cycles from producer issue until `consumer` may issue, for the value in `reg`."""
    first = producer.instructions[0]
    if reg == first.writeback_reg:
        return profile["instruction_classes"]["int_alu"]["latency"]
    if producer.is_load:
        table = profile["memory"]["load_to_use_cycles"]
        # The pointer-chase fast path: a load's first result used as a plain [base] or [base, #imm].
        if reg.startswith("v"):
            latency = table["simd"]
        elif consumer.instructions[0].address_regs == [consumer_reg] and reg == first.dst_regs[0]:
            latency = table["ptr_chase"]
        else:
            latency = table["alu"]
    else:
        latency = producer.latency
    # Late forwarding into the addend of a multiply-accumulate.
    user = consumer.instructions[-1]
    if consumer_reg == user.accumulator_reg:
        accumulate = profile["instruction_classes"][consumer.klass].get("accumulate_latency")
        if accumulate is not None:
            latency = max(0, latency - (consumer.latency - accumulate))
    return latency


def completion_latency(uop: Uop, profile: dict) -> int:
    """Cycles from issue until the uop may retire."""
    if uop.is_load:
        table = profile["memory"]["load_to_use_cycles"]
        return table["simd"] if any(r.startswith("v") for r in uop.dsts) else table["alu"]
    return max(1, uop.latency)


def forwarding_latency(sources: int, crosses_line: bool, rules: dict):
    """Store-issue to load-data cycles, and the stall cause if forwarding fails."""
    base = rules["single_overlap_cycles"]
    if sources == 1:
        return base + (rules["single_cross_64b_penalty"] if crosses_line else 0), None
    if crosses_line:
        return rules["multi_store_cross_64b_fail_cycles"], "STLF_64B_FAIL"
    low, high = rules["multi_store_merge_penalty_range"]
    penalty = low if sources <= 2 else (low + 1 if sources <= 4 else high)
    return base + min(penalty, high), None


class StoreQueue:
    """Memory dependencies from addresses: which in-flight stores feed each load."""

    def __init__(self, trace, profile):
        self.trace = trace
        self.rules = profile["memory"]["stlf_rules"]
        self.profile = profile
        capacity = profile["ooo"]["store_queue"] or 64
        self.recent = deque(maxlen=capacity)  # (tag, address, bytes), oldest first

    def rename(self, uop: Uop, tag, iteration: int) -> list:
        """Returns [(store tag, issue-to-issue cycles, stall cause)] for a load; records a store."""
        if self.trace is None or self.rules is None or not (uop.is_load or uop.is_store):
            return []
        address = self.trace.address(uop.index, iteration)
        if uop.is_store:
            self.recent.append((tag, address, uop.write_bytes))
            return []
        wanted = set(range(address, address + uop.read_bytes))
        sources = []
        for store_tag, start, size in reversed(self.recent):
            hit = wanted.intersection(range(start, start + size))
            if hit:
                sources.append(store_tag)
                wanted -= hit
                if not wanted:
                    break
        if not sources:
            return []
        crosses = address // 64 != (address + uop.read_bytes - 1) // 64
        # Bytes still wanted come from the cache, which counts as one more source to merge.
        latency, cause = forwarding_latency(len(sources) + bool(wanted), crosses, self.rules)
        weight = max(0, latency - completion_latency(uop, self.profile))
        return [(store_tag, weight, cause) for store_tag in sources]


class RenameTable:
    """Maps architectural registers to their latest producer, honouring rename elimination."""

    def __init__(self):
        self.producer = {}

    def rename(self, uop: Uop, tag) -> list:
        """Returns [(producer_tag, producer_reg, consumer_reg)] and records this uop's results."""
        if uop.eliminated:
            instruction = uop.instructions[0]
            for dst in instruction.dst_regs:
                if uop.eliminated == "move_elim":
                    self.producer[dst] = self.producer.get(instruction.src_regs[0])
                else:
                    self.producer[dst] = None  # zeroing: breaks the dependency
            return []
        deps = [(*self.producer[r], r) for r in uop.srcs if self.producer.get(r)]
        for dst in uop.dsts:
            self.producer[dst] = (tag, dst)
        return deps


def bandwidth_mode(uops: list, profile: dict) -> dict:
    """Read/write bytes per cycle that serve this loop fastest.

    The profile lists per-cycle modes (e.g. 48 read + 16 write, or 32 + 32). The load/store
    unit can use a different one each cycle, so a mixed loop may blend two of them.
    """
    read, write = sum(u.read_bytes for u in uops), sum(u.write_bytes for u in uops)
    modes = profile["memory"]["lsu"]["bytes_per_cycle_modes"]

    def cycles(mode):
        return max(read / mode["read"] if mode["read"] else float(bool(read)) * 1e9,
                   write / mode["write"] if mode["write"] else float(bool(write)) * 1e9)

    candidates = [{"read": m["read"], "write": m["write"]} for m in modes]
    for i, first in enumerate(modes):
        for second in modes[i + 1:]:
            # the share of cycles in `first` at which reads and writes finish together
            slope = read * (first["write"] - second["write"]) - write * (first["read"] - second["read"])
            if not slope:
                continue
            share = (write * second["read"] - read * second["write"]) / slope
            if 0 < share < 1:
                candidates.append({k: share * first[k] + (1 - share) * second[k] for k in ("read", "write")})
    return min(candidates, key=cycles)


def unmodeled(loop, profile: dict, hierarchy: bool = False) -> list:
    notes = ["single core: no coherence traffic or contention" if hierarchy else
             "L1 hits assumed; no cache or TLB effects",
             "branches assumed predicted", "scheduler queue capacity not modelled"]
    if loop is not None and len(loop.blocks) > 1:
        notes.append("loop has internal branches: every path is counted each iteration")
    ooo = profile["ooo"]
    missing = [k for k in ("prf_int_64", "prf_fp_vec", "prf_flags", "load_queue", "store_queue") if ooo[k] is None]
    if missing:
        notes.append(f"unconstrained (not in profile): {', '.join(missing)}")
    return notes
