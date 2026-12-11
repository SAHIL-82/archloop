"""Oryon instruction fetch: 16-instruction windows from L1I, with no uop cache or loop buffer.

A window starts wherever the previous one ended (it need not be line aligned), ends at a taken
branch, and costs a second cycle if it runs across a 4 KB page. The model consumes the executed
instruction stream and gives each instruction the cycles it adds before it can be fetched.
"""
from dataclasses import dataclass

from simulators.engine.memory import SetAssociative
from simulators.oryon import branch

LINE_BYTES = 64


@dataclass(frozen=True)
class Fetch:
    """One executed instruction. `kind` is a `branch.kind_of` value, or None for non-branches."""
    pc: int
    kind: str = None
    taken: bool = False
    target: int = None


@dataclass
class Delay:
    cycles: int  # after the previous instruction was fetched; 0 = same window
    flush: bool = False  # fetch restarts only once the previous instruction, a branch, has resolved


@dataclass
class FrontEndStats:
    instructions: int = 0
    cycles: int = 0
    windows: int = 0
    page_splits: int = 0
    l1i_misses: int = 0
    itlb_misses: int = 0  # counted only: no refill cost is published
    decode_redirects: int = 0
    mispredicts: int = 0

    @property
    def ipc(self) -> float:
        return self.instructions / self.cycles if self.cycles else 0.0


class FetchUnit:
    def __init__(self, profile: dict):
        self.config = profile["oryon_ext"]["frontend"]
        fetch = self.config["fetch"]
        self.decode_width = profile["frontend"]["decode_width"]
        self.mispredict_cycles = profile["ooo"]["mispredict_penalty_cycles"]
        self.branches = branch.BranchUnit(profile)
        self.l1i = SetAssociative(fetch["l1i_sets"], fetch["l1i_ways"])
        self.itlb = SetAssociative(fetch["itlb_entries"] // fetch["itlb_ways"], fetch["itlb_ways"])
        self.reset_stats()
        self._count, self._pc, self._line, self._page, self._outcome = 0, None, None, None, None
        self._redirected = True

    def reset_stats(self):
        """Keep the caches and predictors, forget the counts (for measuring after a warm-up)."""
        self.stats = FrontEndStats()

    def step(self, item: Fetch) -> Delay:
        fetch, stats = self.config["fetch"], self.stats
        delay = Delay(0)
        page = item.pc // fetch["page_bytes"]
        if self._redirected or self._count >= fetch["window_instructions"]:
            delay.cycles += 1
            self._count = 0
            stats.windows += 1
        elif page != self._pc // fetch["page_bytes"]:
            delay.cycles += fetch["page_split_cycles"] - 1
            stats.page_splits += 1
        if self._outcome == branch.DECODE_REDIRECT:
            delay.cycles += self.config["btb"]["decode_redirect_cycles"]
        elif self._outcome == branch.MISPREDICT:
            delay.cycles += self.mispredict_cycles
            delay.flush = True

        line = item.pc // LINE_BYTES
        if line != self._line and not self.l1i.touch(line):
            self.l1i.insert(line)
            stats.l1i_misses += 1
            delay.cycles += fetch["l1i_miss_line_cycles"] - 1  # one cycle overlaps the window itself
        if page != self._page and not self.itlb.touch(page):
            self.itlb.insert(page)
            stats.itlb_misses += 1

        self._count += 1
        self._pc, self._line, self._page = item.pc, line, page
        self._outcome = None
        if item.kind:
            self._outcome = self.branches.resolve(item.pc, item.kind, item.taken, item.target)
            stats.decode_redirects += self._outcome == branch.DECODE_REDIRECT
            stats.mispredicts += self._outcome == branch.MISPREDICT
        # A mispredicted not-taken branch also restarts fetch.
        self._redirected = bool(item.kind) and (item.taken or self._outcome == branch.MISPREDICT)
        stats.instructions += 1
        return delay

    def run(self, stream) -> FrontEndStats:
        """Front end alone, feeding a decoder that takes `decode_width` a cycle and never stalls."""
        fetched, decoded = 0, []
        for item in stream:
            delay = self.step(item)
            if delay.flush and decoded:
                fetched = max(fetched, decoded[-1])
            fetched += delay.cycles
            earliest = decoded[-self.decode_width] + 1 if len(decoded) >= self.decode_width else 0
            decoded.append(max(fetched, earliest))
        self.stats.cycles = decoded[-1] if decoded else 0
        return self.stats
