"""uops.info lookup, and the micro-op model both x86 engines are built on.

`annotate` matches one parsed instruction to its table record and derives what it reads, writes
and how long that takes. `build_units` turns a block into front-end units (one instruction, or a
macro-fused pair), each with its fused-domain slot count and port-bound micro-ops.
"""
import gzip
import itertools
import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from simulators.engine.model import UnmodeledInstruction

X86_DIR = Path(__file__).resolve().parent

# ---- registers ---------------------------------------------------------------

_REGISTERS = {}  # name -> (family, kind, width)
for _full, _d, _w, _lows in [("rax", "eax", "ax", ("al", "ah")), ("rbx", "ebx", "bx", ("bl", "bh")),
                             ("rcx", "ecx", "cx", ("cl", "ch")), ("rdx", "edx", "dx", ("dl", "dh")),
                             ("rsi", "esi", "si", ("sil",)), ("rdi", "edi", "di", ("dil",)),
                             ("rbp", "ebp", "bp", ("bpl",)), ("rsp", "esp", "sp", ("spl",))]:
    _REGISTERS.update({_full: (_full, "R64", 64), _d: (_full, "R32", 32), _w: (_full, "R16", 16)})
    _REGISTERS.update({low: (_full, "R8", 8) for low in _lows})
for _n in range(8, 16):
    _REGISTERS.update({f"r{_n}": (f"r{_n}", "R64", 64), f"r{_n}d": (f"r{_n}", "R32", 32),
                       f"r{_n}w": (f"r{_n}", "R16", 16), f"r{_n}b": (f"r{_n}", "R8", 8)})
for _n in range(32):
    for _prefix, _width in (("xmm", 128), ("ymm", 256), ("zmm", 512)):
        _REGISTERS[f"{_prefix}{_n}"] = (f"zmm{_n}", _prefix.upper(), _width)
for _n in range(8):
    _REGISTERS[f"k{_n}"] = (f"k{_n}", "K", 64)
_REGISTERS["rip"] = ("rip", "R64", 64)


def register(name: str):
    """(family, kind, width) of a register name, or None. eax -> rax, ymm3 -> zmm3."""
    return _REGISTERS.get(name.lower())


# ---- table -------------------------------------------------------------------

_JCC = {"je": "JZ", "jne": "JNZ", "ja": "JNBE", "jae": "JNB", "jnc": "JNB", "jc": "JB", "jnae": "JB",
        "jna": "JBE", "jg": "JNLE", "jge": "JNL", "jnge": "JL", "jng": "JLE", "jpe": "JP", "jpo": "JNP"}
_CONDITIONS = {"e": "z", "ne": "nz", "a": "nbe", "ae": "nb", "nc": "nb", "c": "b", "nae": "b", "na": "be",
               "g": "nle", "ge": "nl", "nge": "l", "ng": "le", "pe": "p", "po": "np"}


def table_mnemonic(mnemonic: str) -> str:
    if mnemonic in _JCC:
        return _JCC[mnemonic]
    for prefix in ("cmov", "set"):
        if mnemonic.startswith(prefix):
            condition = mnemonic[len(prefix):]
            return (prefix + _CONDITIONS.get(condition, condition)).upper()
    return "MOV" if mnemonic == "movabs" else mnemonic.upper()


@lru_cache(maxsize=None)
def table(arch: str) -> dict:
    """{(mnemonic, "op, op"): record}. Encoding variants (ADD_01, ADD_03) collapse to the lowest."""
    with gzip.open(X86_DIR / "data" / "uops" / f"{arch}.json.gz") as handle:
        rows = json.load(handle)["instructions"]
    index = {}
    for row in rows:
        head, _, rest = row["string"].partition(" (")
        # LEA_B_D8 names an addressing form; elsewhere a two-hex-digit suffix names an opcode.
        base = head if head.startswith("LEA") else re.sub(r"_[0-9A-F]{2}$", "", head)
        key = (base, rest[:-1])
        rank = (head != base, head)
        if key not in index or rank < index[key][0]:
            index[key] = (rank, row)
    return {key: row for key, (_, row) in index.items()}


def _operand_tokens(operand, instruction) -> list:
    """Spellings uops.info may use for this operand, most generic first."""
    kind = operand.kind
    if kind == "MEM":
        return [f"M{operand.width}"]
    if kind == "IMM":
        value = operand.value
        sizes = [bits for bits in (8, 16, 32, 64)
                 if value is None and bits == 32 or value is not None and -(1 << bits - 1) <= value < 1 << bits - 1]
        return [f"I{bits}" for bits in sizes] + ([str(value)] if value in (0, 1) else [])
    if kind == "LABEL":
        return ["Rel8", "Rel32"] if instruction.length in (None, 2) else ["Rel32", "Rel8"]
    if kind == "R8":
        high = operand.reg in ("ah", "bh", "ch", "dh")
        return ["R8h" if high else "R8l", operand.reg.upper()]
    if kind in ("R16", "R32", "R64", "XMM"):
        return [kind, operand.reg.upper()]
    return [kind]


def lookup(instruction, arch: str):
    """The table record for a parsed instruction, or None."""
    index = table(arch)
    name = table_mnemonic(instruction.mnemonic)
    if "lock" in instruction.prefixes:
        name += "_LOCK"
    if name == "LEA":
        mem = instruction.mem
        if mem.base == "rip":
            head = "LEA_R_D32"
        else:
            parts = ["LEA"] + (["B"] if mem.base else [])
            if mem.index:
                parts.append("IS" if mem.scale > 1 else "I")
            if mem.disp or mem.symbol or not mem.base:
                parts.append("D8" if mem.base and -128 <= mem.disp < 128 and not mem.symbol else "D32")
            head = "_".join(parts)
        found = index.get((head, instruction.operands[0].kind))
        return found
    for signature in itertools.product(*[_operand_tokens(o, instruction) for o in instruction.operands]):
        found = index.get((name, ", ".join(signature)))
        if found:
            return found
    if not instruction.operands:
        return next((row for (head, _), row in index.items() if head == name and not row["operands"]), None)
    return None


# ---- fallback to the profile's instruction classes ---------------------------

_NO_FLAGS = ("mov", "lea", "nop", "not", "push", "pop")


def instruction_class(instruction) -> str:
    m = instruction.mnemonic
    vector = any(o.kind in ("XMM", "YMM", "ZMM") for o in instruction.operands)
    if instruction.is_branch:
        return "branch"
    if m == "nop":
        return "nop"
    if "mov" in m or "broadcast" in m:
        if instruction.is_store:
            return "store"
        return "load" if instruction.is_load else ("simd_logic" if vector else "int_alu")
    if vector:
        if re.match(r"v?f(n)?m(add|sub)", m):
            return "fp_fma"
        if re.match(r"v?(div|sqrt)", m):
            return "fp_div_d"
        if re.match(r"v?mul[sp]", m):
            return "fp_mul"
        if re.match(r"v?(add|sub|min|max|cvt|cmp|hadd|u?comi)", m):
            return "fp_add"
        return "simd_int_add" if re.match(r"v?p(add|sub)", m) else "simd_logic"
    if m.endswith("mul"):
        return "int_mul"
    return "int_div" if m.endswith("div") else "int_alu"


def _port_text(ports) -> str:
    letters = {"p10": "B", "p11": "A"}
    return "p" + "".join(letters.get(p, p[1:]) for p in ports)


def fallback_record(instruction, profile: dict) -> dict:
    """A table-shaped record made from `profile.instruction_classes`."""
    name = instruction_class(instruction)
    timing = profile["instruction_classes"].get(name)
    if timing is None:
        raise UnmodeledInstruction(f"no timing for: {instruction.raw_line.strip()}")
    pure_access = name in ("load", "store")
    groups = []
    if instruction.is_load:
        groups.append("1*p23")
    if timing["ports"] and not pure_access:
        groups.append(f"{timing['uops']}*{_port_text(timing['ports'])}")
    if instruction.is_store:
        groups += ["1*p237", "1*p4"]

    info = []
    for number, operand in enumerate(instruction.operands, 1):
        first = number == 1 and not instruction.is_branch
        writes = first and instruction.mnemonic not in ("cmp", "test")
        reads = not first or not writes or (len(instruction.operands) < 3 and "mov" not in instruction.mnemonic)
        kind = {"MEM": "mem", "IMM": "imm", "LABEL": "relbr"}.get(operand.kind, "reg")
        info.append({"idx": number, "type": kind, "r": reads, "w": writes, "width": operand.width,
                     "suppressed": False, "fixed_reg": None})
    vector = any(o.kind in ("XMM", "YMM", "ZMM") for o in instruction.operands)
    if instruction.is_branch or (not vector and not instruction.mnemonic.startswith(_NO_FLAGS)):
        info.append({"idx": len(info) + 1, "type": "flags", "r": instruction.is_branch,
                     "w": not instruction.is_branch, "width": None, "suppressed": True, "fixed_reg": None})
    latency = [{"start": a["idx"], "end": b["idx"], "cycles": timing["latency"]}
               for a in info if a["r"] and a["type"] in ("reg", "flags")
               for b in info if b["w"] and b["type"] in ("reg", "flags")]
    slots = max(1, timing["uops"])
    return {"string": f"fallback:{name}", "uops": len(groups), "uops_retire_slots": slots, "uops_mite": slots,
            "uops_ms": 0, "ports": "+".join(groups) or None, "complex_decoder": None, "div_cycles": None,
            "indexed": None, "same_reg": None, "latency": latency, "operand_info": info, "macro_fusible": [],
            "lat_min": timing["latency"]}


# ---- annotation --------------------------------------------------------------

_ZERO_IDIOMS = re.compile(r"^(xor|sub|v?xorp[sd]|v?pxor[dq]?|v?psub[bwdq]|v?pcmpgt[bwdq])$")
_MOVES = re.compile(r"^(mov|v?mov(ap[sd]|up[sd]|dq[au](8|16|32|64)?))$")
VECTOR_KINDS = ("XMM", "YMM", "ZMM")


def is_zero_idiom(instruction) -> bool:
    """Self-zeroing: both sources are the same register, so the old value is not needed."""
    if not _ZERO_IDIOMS.match(instruction.mnemonic) or instruction.mem or len(instruction.operands) < 2:
        return False
    a, b = instruction.operands[-2:]
    return a.reg is not None and a.reg == b.reg and a.kind not in ("R8", "R16")


def annotate(instruction, profile: dict) -> None:
    """Fill in record, reads, writes and latencies. Safe to call again once the length is known."""
    record = lookup(instruction, profile["x86_ext"]["uops_table"]["arch"])
    visible = [o for o in record["operand_info"] if not o["suppressed"]] if record else []
    if record is None or (instruction.mnemonic != "lea" and len(visible) != len(instruction.operands)):
        record = fallback_record(instruction, profile)
    instruction.record, instruction.fallback = record, record["string"].startswith("fallback:")

    info = record["operand_info"]
    accessed = [e for e in info if e["type"] == "mem" and not e["suppressed"]]
    if accessed and not instruction.fallback and instruction.mnemonic not in ("lea", "nop"):
        instruction.is_load = any(e["r"] for e in accessed)
        instruction.is_store = any(e["w"] for e in accessed)
    explicit = iter(instruction.operands)
    resolved = {}  # operand idx -> register family, "flags", "mem" or None
    reads, writes = [], []
    for entry in info:
        operand = None if entry["suppressed"] else next(explicit, None)
        if entry["type"] == "flags":
            name = "flags"
        elif entry["type"] in ("mem", "agen"):
            name = "mem"
        elif operand is not None:
            name = register(operand.reg)[0] if operand.reg else None
        else:
            fixed = register(entry["fixed_reg"] or "")
            name = fixed[0] if fixed else None
        resolved[entry["idx"]] = name
        if name in (None, "mem", "rip"):
            continue
        if entry["r"]:
            reads.append(name)
        if entry["w"]:
            writes.append(name)
            if operand is not None and operand.kind in ("R8", "R16"):  # the rest of the register survives
                reads.append(name)

    mem = instruction.mem
    addresses = [register(r)[0] for r in (mem.base, mem.index) if r and r != "rip"] if mem else []
    if instruction.mnemonic == "lea":  # address arithmetic, not a memory access
        reads, addresses = reads + addresses, []
    instruction.zero_idiom = is_zero_idiom(instruction)
    if instruction.zero_idiom:
        reads = []
    instruction.data_reads = list(dict.fromkeys(reads))
    instruction.addr_regs = list(dict.fromkeys(addresses))
    instruction.writes = list(dict.fromkeys(writes))

    sources = [o.reg for o in instruction.operands[1:] if o.reg]
    same = len(sources) > 1 and len(set(sources)) == 1
    latency, address_latency = {}, {}
    for entry in record["latency"]:
        source, target = resolved.get(entry["start"]), resolved.get(entry["end"])
        if target in (None, "mem"):
            continue
        if source == "mem":
            exact = "cycles_addr" in entry and not entry.get("cycles_addr_is_upper_bound")
            if instruction.mnemonic == "lea":
                for reg in reads:
                    latency[(reg, target)] = entry.get("cycles_addr", 1)
            elif exact:
                address_latency[target] = entry["cycles_addr"]
            continue
        value = entry.get("cycles_same_reg") if same and "cycles_same_reg" in entry else None
        if value is None:
            value = next((entry[k] for k in ("cycles", "min_cycles", "max_cycles") if k in entry), None)
        if source is not None and value is not None:
            latency[(source, target)] = max(value, latency.get((source, target), 0))
    instruction.latency, instruction.address_latency = latency, address_latency


# ---- micro-ops and units -----------------------------------------------------

@dataclass
class MicroOp:
    kind: str  # load | compute | store_addr | store_data
    ports: tuple  # eligible port indices
    port_cycles: int = 1

    @property
    def is_load(self) -> bool:
        return self.kind == "load"

    @property
    def is_store(self) -> bool:
        return self.kind in ("store_addr", "store_data")


@dataclass
class Unit:
    index: int
    instructions: list
    slots: int = 1  # fused-domain uops at issue (after unlamination)
    decoded_uops: int = 1  # fused-domain uops in the decoders and DSB
    uops: list = field(default_factory=list)
    data_reads: list = field(default_factory=list)
    addr_regs: list = field(default_factory=list)
    writes: list = field(default_factory=list)
    latency: dict = field(default_factory=dict)  # write -> cycles from the compute uop's dispatch
    edges: list = field(default_factory=list)  # (read register, written register, cycles)
    load_latency: int = 0
    eliminated: str = None  # zero_idiom | move_elim | nop
    unlaminated: bool = False
    is_branch: bool = False
    vector: bool = False
    needs_complex: bool = False
    uops_ms: int = 0
    div_cycles: int = 0

    @property
    def text(self) -> str:
        return " + ".join(i.text for i in self.instructions)


def _measurement(instruction) -> dict:
    record = instruction.record
    if instruction.zero_idiom:
        return record["same_reg"] or {**record, "uops": 0, "ports": None}
    if instruction.mem and instruction.mem.mode == "sib_indexed" and record["indexed"]:
        return record["indexed"]
    return record


def _micro_ops(instruction, ports_text, port_index) -> list:
    letters = {"A": "p11", "B": "p10"}
    uops, loaded = [], False
    for term in (ports_text or "").split("+"):
        if not term:
            continue
        count, _, group = term.partition("*")
        try:
            ports = tuple(sorted(port_index[letters.get(c, f"p{c}")] for c in group[1:]))
        except KeyError as exc:
            raise UnmodeledInstruction(f"unknown port in {group!r}: {instruction.text}") from exc
        names = {f"p{c}" for c in group[1:]}
        for _ in range(int(count)):
            if names <= {"p2", "p3", "p7", "pA"}:
                if instruction.is_load and not loaded and "p7" not in names:
                    kind, loaded = "load", True
                else:
                    kind = "store_addr" if instruction.is_store else "load"
            elif names <= {"p4", "p9"} and instruction.is_store:
                kind = "store_data"
            else:
                kind = "compute"
            uops.append(MicroOp(kind, ports))
    # Loads first: the compute uop of a load-op waits for its data.
    return sorted(uops, key=lambda u: ("load", "compute", "store_addr", "store_data").index(u.kind))


def _unit(index, instruction, profile, port_index) -> Unit:
    record, measured = instruction.record, _measurement(instruction)
    base = record["uops_retire_slots"] or record["uops"] or 1
    slots = measured.get("uops_retire_slots") or base
    unit = Unit(index=index, instructions=[instruction], slots=slots, decoded_uops=base,
                unlaminated=slots > base, is_branch=instruction.is_branch,
                vector=any(o.kind in VECTOR_KINDS for o in instruction.operands),
                uops_ms=measured.get("uops_ms") or 0, div_cycles=measured.get("div_cycles") or 0,
                data_reads=list(instruction.data_reads), addr_regs=list(instruction.addr_regs),
                writes=list(instruction.writes))
    unit.needs_complex = bool(record.get("complex_decoder")) or (measured.get("uops_mite") or base) > 1
    unit.uops = _micro_ops(instruction, measured["ports"], port_index)

    register_move = (_MOVES.match(instruction.mnemonic) and not instruction.mem and not unit.uops
                     and len(instruction.operands) == 2 and all(o.reg for o in instruction.operands))
    if instruction.zero_idiom and not unit.uops:
        unit.eliminated = "zero_idiom"
    elif register_move:
        unit.eliminated = "move_elim"
    elif instruction.mnemonic == "nop":
        unit.eliminated, unit.data_reads, unit.addr_regs = "nop", [], []

    computes = any(u.kind == "compute" for u in unit.uops)
    if instruction.is_load:
        kind = "simd" if unit.vector else "alu"
        unit.load_latency = profile["memory"]["load_to_use_cycles"][kind]
        if not computes and instruction.address_latency:
            unit.load_latency = max(instruction.address_latency.values())
    for target in unit.writes:
        known = [v for (_, to), v in instruction.latency.items() if to == target]
        default = max(known) if known else (0 if instruction.is_load and not computes else record["lat_min"] or 1)
        if unit.eliminated:
            default = 0
        unit.latency[target] = default
        for source in unit.data_reads:
            cycles = 0 if unit.eliminated else instruction.latency.get((source, target), default)
            unit.edges.append((source, target, cycles))
        if instruction.is_load:
            for source in unit.addr_regs:
                unit.edges.append((source, target, unit.load_latency + (default if computes else 0)))
    return unit


def _fuses(setter, branch) -> bool:
    name = table_mnemonic(branch.mnemonic)
    return branch.is_branch and any(f.partition(" ")[0] == name for f in setter.record["macro_fusible"])


def _fuse(first: Unit, second: Unit) -> Unit:
    """A flag setter and its conditional jump: one slot, executed on the jump's ports."""
    jump = second.uops[0]
    loads = [u for u in first.uops if u.kind == "load"]
    first.instructions = first.instructions + second.instructions
    first.uops = loads + [MicroOp("compute", jump.ports)]
    first.is_branch = True
    return first


def build_units(instructions, profile: dict) -> list:
    port_index = {p["id"]: p["index"] for p in profile["ports"]}
    units = []
    for instruction in instructions:
        if instruction.mnemonic in ("call", "ret", "syscall"):
            raise UnmodeledInstruction(f"cannot model: {instruction.text}")
        unit = _unit(len(units), instruction, profile, port_index)
        previous = units[-1] if units else None
        if (previous and len(previous.instructions) == 1 and unit.uops
                and _fuses(previous.instructions[0], instruction)):
            _fuse(previous, unit)
        else:
            units.append(unit)
    return units
