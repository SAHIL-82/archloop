"""Oryon branch prediction: L1 BTB, TAGE direction predictor, indirect predictor and return stack.

Table geometry and the path-history update follow the profile's `oryon_ext.frontend`. The hash
functions are this model's own (the real ones are not published), so aliasing between particular
branches will not match hardware.
"""
from simulators.engine.memory import SetAssociative

HIT, DECODE_REDIRECT, MISPREDICT = "hit", "decode_redirect", "mispredict"
_CALLS = ("bl", "blr", "blraa", "blrab", "blraaz", "blrabz")


def kind_of(mnemonic: str) -> str:
    """cond, direct, call, indirect, indirect_call or return."""
    if mnemonic.startswith(("b.", "bc.")) or mnemonic in ("cbz", "cbnz", "tbz", "tbnz"):
        return "cond"
    if mnemonic == "b":
        return "direct"
    if mnemonic == "bl":
        return "call"
    if mnemonic.startswith("ret"):
        return "return"
    return "indirect_call" if mnemonic in _CALLS else "indirect"


def _fold(value: int, bits: int) -> int:
    out = 0
    while value:
        out ^= value & ((1 << bits) - 1)
        value >>= bits
    return out


class PathHistory:
    """PHRT takes target bits [31:2], PHRB branch address bits [5:2], on every taken branch."""

    def __init__(self, config: dict):
        self.shift = config["shift"]
        self.phrt_mask = (1 << config["phrt_bits"]) - 1
        self.phrb_mask = (1 << config["phrb_bits"]) - 1
        self.phrt = self.phrb = 0

    def update(self, pc: int, target: int):
        self.phrt = ((self.phrt << self.shift) ^ ((target >> 2) & 0x3FFFFFFF)) & self.phrt_mask
        self.phrb = ((self.phrb << self.shift) ^ ((pc >> 2) & 0xF)) & self.phrb_mask


class Btb:
    """Set-indexed by PC[11:2]; each entry also remembers the last target."""

    def __init__(self, config: dict):
        self.array = SetAssociative(config["entries"] // config["ways"], config["ways"])
        self.targets = {}

    def lookup(self, pc: int) -> bool:
        return self.array.touch(pc >> 2)

    def target(self, pc: int):
        return self.targets.get(pc >> 2) if pc >> 2 in self.array else None

    def allocate(self, pc: int, target: int):
        victim = self.array.insert(pc >> 2)
        if victim:
            self.targets.pop(victim[0], None)
        self.targets[pc >> 2] = target


class Tage:
    """A bimodal base and tagged tables ordered longest history first."""

    def __init__(self, config: dict, history: PathHistory):
        self.history = history
        self.tables = config["tables"]
        self.tag_bits = config["tag_bits"]
        self.top = (1 << config["counter_bits"]) - 1
        self.base = [1] * config["base_entries"]  # 2-bit, weakly not taken
        self.sets = [{} for _ in self.tables]  # per table: set index -> {tag: [counter, useful]}

    def _slot(self, number: int, pc: int):
        table = self.tables[number]
        t = self.history.phrt & ((1 << table["phrt_bits"]) - 1)
        b = self.history.phrb & ((1 << table["phrb_bits"]) - 1)
        word = (pc >> 2) & 0x7FF  # PC[12:2]
        bits = table["index_bits"]
        index = _fold(word, bits) ^ _fold(t, bits) ^ _fold(b, bits - 1)
        tag = word ^ _fold(t, self.tag_bits) ^ (_fold(b, self.tag_bits - 1) << 1)
        return index, tag

    def predict(self, pc: int):
        """(taken, state to hand back to `update`)."""
        slots = [self._slot(n, pc) for n in range(len(self.tables))]
        hits = [n for n, (index, tag) in enumerate(slots) if tag in self.sets[n].get(index, ())]
        base = self.base[(pc >> 2) % len(self.base)] >= 2

        def direction(n):
            index, tag = slots[n]
            return self.sets[n][index][tag][0] > self.top // 2

        taken = direction(hits[0]) if hits else base
        alternate = direction(hits[1]) if len(hits) > 1 else base
        return taken, (slots, hits[0] if hits else None, taken, alternate)

    def update(self, pc: int, taken: bool, state):
        slots, provider, predicted, alternate = state
        if provider is None:
            at = (pc >> 2) % len(self.base)
            self.base[at] = min(3, self.base[at] + 1) if taken else max(0, self.base[at] - 1)
        else:
            index, tag = slots[provider]
            entry = self.sets[provider][index][tag]
            entry[0] = min(self.top, entry[0] + 1) if taken else max(0, entry[0] - 1)
            if predicted != alternate:
                entry[1] = int(predicted == taken)
        if predicted == taken:
            return
        # Allocate in one table with a longer history than the provider, the shortest such first.
        longer = range((len(self.tables) if provider is None else provider) - 1, -1, -1)
        for n in longer:
            index, tag = slots[n]
            ways = self.sets[n].setdefault(index, {})
            if len(ways) >= self.tables[n]["ways"]:
                victim = next((k for k, v in ways.items() if not v[1]), None)
                if victim is None:
                    continue
                del ways[victim]
            ways[tag] = [self.top // 2 + 1 if taken else self.top // 2, 0]
            return
        for n in longer:  # every candidate set was useful: age them
            for entry in self.sets[n][slots[n][0]].values():
                entry[1] = 0


class IndirectPredictor:
    """Targets keyed by branch address, set chosen by address and path history."""

    def __init__(self, config: dict, history: PathHistory):
        self.history = history
        self.ways = config["ways"]
        self.sets = [{} for _ in range(config["sets"])]

    def _set(self, pc: int):
        bits = len(self.sets).bit_length() - 1
        return self.sets[(_fold(pc >> 2, bits) ^ _fold(self.history.phrt, bits)) % len(self.sets)]

    def predict(self, pc: int):
        return self._set(pc).get(pc)

    def update(self, pc: int, target: int):
        entries = self._set(pc)
        entries.pop(pc, None)
        if len(entries) >= self.ways:
            del entries[next(iter(entries))]
        entries[pc] = target


class ReturnStack:
    """Circular: a call past the capacity overwrites the oldest entry."""

    def __init__(self, entries: int):
        self.slots = [None] * entries
        self.top = self.count = 0

    def push(self, address: int):
        self.slots[self.top] = address
        self.top = (self.top + 1) % len(self.slots)
        self.count = min(self.count + 1, len(self.slots))

    def pop(self):
        if not self.count:
            return None
        self.top = (self.top - 1) % len(self.slots)
        self.count -= 1
        return self.slots[self.top]


class BranchUnit:
    def __init__(self, profile: dict):
        config = profile["oryon_ext"]["frontend"]
        self.history = PathHistory(config["phr"])
        self.btb = Btb(config["btb"])
        self.tage = Tage(config["tage"], self.history)
        self.indirect = IndirectPredictor(config["indirect"], self.history)
        self.ras = ReturnStack(config["ras_entries"])

    def resolve(self, pc: int, kind: str, taken: bool, target: int) -> str:
        """Predict one executed branch, train on its outcome and say what the prediction cost."""
        wrong = False
        if kind == "cond":
            predicted, state = self.tage.predict(pc)
            self.tage.update(pc, taken, state)
            wrong = predicted != taken
        elif kind == "return":
            wrong = self.ras.pop() != target
        elif kind in ("indirect", "indirect_call"):
            predicted = self.indirect.predict(pc)
            wrong = (self.btb.target(pc) if predicted is None else predicted) != target
            self.indirect.update(pc, target)
        if kind in ("call", "indirect_call"):
            self.ras.push(pc + 4)
        if not taken:
            return MISPREDICT if wrong else HIT
        known = self.btb.lookup(pc)
        self.btb.allocate(pc, target)
        self.history.update(pc, target)
        if wrong:
            return MISPREDICT
        return HIT if known else DECODE_REDIRECT
