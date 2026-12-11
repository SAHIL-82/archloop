"""Run one loop through Oryon's front end and flat rename/retire unit.

Execution uses the shared engine's greedy port model with the profile's instruction classes. The
16-port schedulers, data caches and TLB are not modelled yet, so these results are a front-end and
rename study, not a performance prediction.
"""
from dataclasses import dataclass

from simulators.engine import ooo_sim
from simulators.oryon import branch, ifu

LABEL = "Oryon front-end/rename study, not a prediction"
UNMODELED = [
    "issue queues and the 16-port scheduler (ports are picked greedily)",
    "data caches, store forwarding and DTLB: every access hits L1",
    "ITLB refill cost",
    "load/store byte rates are placeholders that penalise mixed loads and stores",
    "internal branches are taken as never taken; the closing branch as always taken",
]


@dataclass
class StudyResult:
    label: str
    sim: ooo_sim.SimResult
    front_end: ifu.FrontEndStats


class _Gate:
    """`ooo_sim` fetch gate: replays the fetch unit's delays against the core's clock."""

    def __init__(self, delays: list, mispredict_cycles: int):
        self.delays, self.penalty = delays, mispredict_cycles
        self.position, self.last = 0, -1

    def __call__(self, index: int, cycle: int, dyns: list) -> bool:
        uop = dyns[index].uop
        if not uop.slots:  # a writeback uop travels with its instruction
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


def simulate_loop(loop, profile: dict, iterations: int = 16) -> StudyResult:
    """`loop` is a parser Loop or instruction list already tagged by `oryon.decode`."""
    instructions = getattr(loop, "instructions", loop)
    unit = ifu.FetchUnit(profile)
    delays = [unit.step(item) for item in loop_stream(instructions, iterations)]
    gate = _Gate(delays, unit.mispredict_cycles)
    sim = ooo_sim.simulate(loop, profile, iterations=iterations, fetch_gate=gate)
    sim.unmodeled = list(UNMODELED)
    return StudyResult(LABEL, sim, unit.stats)
