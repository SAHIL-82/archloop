"""Run one loop through Oryon's front end, rename/retire unit and 16-port back end.

Data accesses are ideal L1 hits: caches, store forwarding and the TLB are not modelled yet, so these
results are a core study, not a performance prediction.
"""
from dataclasses import dataclass

from simulators.engine import ooo_sim
from simulators.oryon import branch, ifu
from simulators.oryon.backend import OryonBackEnd

LABEL = "Oryon core study (ideal L1D), not a prediction"
MEMORY_LABEL = "Oryon core and memory study, not a prediction"
_FRONT = ["ITLB refill cost", "internal branches are taken as never taken; the closing branch as always taken"]
UNMODELED = ["data caches, store forwarding and DTLB: every access hits L1", *_FRONT]
MEMORY_UNMODELED = [
    "other cores: no coherence traffic, shared-cache contention or shared bandwidth",
    "the 0x8154 correlation/replay prefetcher; only linear strides are prefetched",
    "physical page placement: caches are indexed with virtual addresses",
    *_FRONT,
]


@dataclass
class StudyResult:
    label: str
    sim: ooo_sim.SimResult
    front_end: ifu.FrontEndStats
    back_end: OryonBackEnd


class _Gate:
    """`ooo_sim` fetch gate: replays the fetch unit's delays against the core's clock."""

    def __init__(self, delays: list, mispredict_cycles: int):
        self.delays, self.penalty = delays, mispredict_cycles
        self.position, self.last = 0, -1

    def __call__(self, index: int, cycle: int, dyns: list) -> bool:
        uop = dyns[index].uop
        if not uop.slots or uop.cracked:  # writeback and cracked uops travel with their instruction
            return True
        delays = self.delays[self.position:self.position + len(uop.instructions)]
        wait = sum(d.cycles for d in delays)
        if delays[0].flush:
            previous = next(d for d in reversed(dyns[:index]) if d.uop.slots)
            if previous.done_at is None or cycle < previous.done_at + wait:
                return False
        elif cycle < self.last + wait:
            return False
        self.position += len(uop.instructions)
        self.last = cycle
        return True


def loop_stream(instructions: list, iterations: int, base: int = 0x10000) -> list:
    """The executed stream. A body without a closing branch repeats as if it were straight-line code."""
    body = []
    for k, i in enumerate(instructions):
        pc = base + 4 * k
        if not i.is_branch:
            body.append(ifu.Fetch(pc))
            continue
        kind = branch.kind_of(i.mnemonic)
        closing = k == len(instructions) - 1
        body.append(ifu.Fetch(pc, kind, closing, base if closing else pc + 4))
    return body * iterations


def simulate_loop(loop, profile: dict, iterations: int = None, memory=None) -> StudyResult:
    """`loop` is a parser Loop or instruction list already tagged by `oryon.decode`.

    memory: an `oryon.memory.OryonOracle`; without one every access hits L1.
    """
    instructions = getattr(loop, "instructions", loop)
    iterations = iterations or (memory.default_iterations if memory else 16)
    unit = ifu.FetchUnit(profile)
    delays = [unit.step(item) for item in loop_stream(instructions, iterations)]
    gate = _Gate(delays, unit.mispredict_cycles)
    back_end = OryonBackEnd(profile)
    sim = ooo_sim.simulate(loop, profile, iterations=iterations, oracle=memory, fetch_gate=gate, backend=back_end)
    sim.unmodeled = list(MEMORY_UNMODELED if memory else UNMODELED)
    return StudyResult(MEMORY_LABEL if memory else LABEL, sim, unit.stats, back_end)
