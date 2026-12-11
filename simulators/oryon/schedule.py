"""Per-instruction Oryon timings: LLVM opcode name, then LLVM's schedule, then our overrides."""
import functools
import json
import re
from dataclasses import dataclass
from pathlib import Path

from simulators.frontend import aarch64_parser as parser
from simulators.oryon.scripts.extract_oryon_sched import resolve

_DATA = Path(__file__).parent / "data" / "sched"
ATOMIC = re.compile(r"^(ldadd|ldclr|ldset|ldeor|ldsmax|ldsmin|ldumax|ldumin|stadd|stclr|stset|steor|swp|cas)"
                    r"(a|l|al)?(b|h)?$")
_PAC = re.compile(r"^(pac|aut)(i|d)(z?)(a|b)(sp|z)?$")
_COUNT = {1: "One", 2: "Two", 3: "Three", 4: "Four"}
_ELEMENT_BITS = {"b": 8, "h": 16, "s": 32, "d": 64, "q": 128}


@dataclass(frozen=True)
class Timing:
    opcode: str
    latency: int
    uops: int
    resources: tuple  # LLVM resource group names
    busy: int  # cycles one pipe stays occupied
    source: str  # derived (pure LLVM), quirk, spec or estimate


@functools.lru_cache(maxsize=None)
def table() -> dict:
    return json.loads((_DATA / "oryon_1.json").read_text())


@functools.lru_cache(maxsize=None)
def overrides() -> list:
    return json.loads((_DATA / "overrides.json").read_text())["overrides"]


# ---- opcode names -----------------------------------------------------------

def _width(operand: str) -> str:
    return "W" if operand.strip().lower().startswith("w") else "X"


def _kind(operand: str) -> str:
    """Register-file letter of a scalar operand: x, w, b, h, s, d, q or v."""
    return operand.strip().lower().lstrip("{ ")[:1]


def _structure(m: str, ops: list, arrangement: str):
    """LD1-LD4 / ST1-ST4 of vector register lists."""
    head = "LD" if m.startswith("ld") else "ST"
    elements = int(m[2])
    listing = ops[0]
    if "}[" in listing:  # single lane
        return f"{head}{elements}i{_ELEMENT_BITS[(arrangement or 's')[-1]]}"
    if m.endswith("r"):
        return f"{head}{elements}Rv{arrangement}"
    registers = len(parser._regs_in(listing)) if elements == 1 else elements
    return f"{head}{elements}{_COUNT[registers]}v{arrangement}"


def _memory(i) -> str:
    m, ops = i.mnemonic, [o.lower() for o in i.operands]
    if re.match(r"^(ld|st)[1-4]r?$", m):
        return _structure(m, ops, i.arrangement)
    address = next((o for o in ops if o.startswith("[")), "")
    indexed = len(parser._regs_in(address)) > 1 if address else False
    mode = "ro" if indexed else "post" if i.writeback_reg and not address.endswith("!") else \
        "pre" if i.writeback_reg else "ui"
    kind = _kind(ops[0]).upper()
    if m in ("ldp", "stp", "ldnp", "stnp"):
        return f"{m.upper()}{kind}{'i' if mode in ('ui', 'ro') else mode}"
    if m == "ldpsw":
        return f"LDPSW{'i' if mode in ('ui', 'ro') else mode}"
    match = re.match(r"^(ld|st)(u?)r(s?)([bhw]?)$", m)
    if not match:
        return None  # exclusives, acquire/release: left to the profile class
    head, unscaled, signed, size = match.groups()
    if signed:
        kind = f"S{size.upper()}" + ("" if size == "w" else _width(ops[0]))
    elif size:
        kind = size.upper() * 2
    if unscaled:
        return f"{head.upper()}UR{kind}i"
    if mode == "ro":
        extend = "roW" if re.search(r"[su]xtw", address) else "roX"
        return f"{head.upper()}R{kind}{extend}"
    return f"{head.upper()}R{kind}{mode}"


def _integer(i):
    m, ops = i.mnemonic, [o.lower() for o in i.operands]
    if not ops:
        return None
    width = _width(ops[0])

    def form(first_source: int) -> str:
        """ri, rr, rs (shifted) or rx (extended) from the operands after the first source."""
        second = ops[first_source + 1] if len(ops) > first_source + 1 else ""
        tail = ops[first_source + 2] if len(ops) > first_source + 2 else ""
        if not second or parser._reg(second) is None:
            return "ri"
        if re.match(r"^[su]xt[bhwx]", tail):
            return "rx"
        return "rs" if tail else "rr"

    if m in ("add", "sub", "adds", "subs", "and", "orr", "eor", "bic", "orn", "eon", "ands", "bics"):
        return f"{m.upper()}{width}{form(1)}"
    if m in ("cmp", "cmn", "tst"):
        return f"{ {'cmp': 'SUBS', 'cmn': 'ADDS', 'tst': 'ANDS'}[m]}{width}{form(0)}"
    if m in ("neg", "negs", "mvn"):  # the first source is the zero register
        second_form = "rs" if len(ops) > 2 else "rr"
        return f"{ {'neg': 'SUB', 'negs': 'SUBS', 'mvn': 'ORN'}[m]}{width}{second_form}"
    if m == "mov":
        if "sp" in ops[:2]:
            return f"ADD{width}ri"
        return f"ORR{width}rr" if parser._reg(ops[1]) else f"MOVZ{width}i"
    if m in ("movz", "movn", "movk"):
        return f"{m.upper()}{width}i"
    if m in ("adc", "sbc", "adcs", "sbcs"):
        return f"{m.upper()}{width}r"
    if m in ("csel", "csinc", "csinv", "csneg", "cset", "cinc", "csetm", "cinv", "cneg"):
        base = {"cset": "csinc", "cinc": "csinc", "csetm": "csinv", "cinv": "csinv", "cneg": "csneg"}.get(m, m)
        return f"{base.upper()}{width}r"
    if m in ("ccmp", "ccmn"):
        return f"{m.upper()}{width}{'r' if parser._reg(ops[1]) else 'i'}"
    if m in ("lsl", "lsr", "asr", "ror"):
        if parser._reg(ops[-1]):
            return f"{m.upper()}V{width}r"
        return {"asr": f"SBFM{width}ri", "ror": f"EXTR{width}rri"}.get(m, f"UBFM{width}ri")
    if m in ("ubfm", "ubfx", "ubfiz", "uxtb", "uxth", "uxtw"):
        return f"UBFM{width}ri"
    if m in ("sbfm", "sbfx", "sbfiz", "sxtb", "sxth", "sxtw"):
        return f"SBFM{width}ri"
    if m in ("bfm", "bfi", "bfxil", "bfc"):
        return f"BFM{width}ri"
    if m == "extr":
        return f"EXTR{width}rri"
    if m in ("clz", "cls", "rbit", "rev", "rev16", "rev32", "rev64"):
        return f"{m.upper()[:3] if m == 'rev' else m.upper()}{width}r"
    if m in ("mul", "madd"):
        return f"MADD{width}rrr"
    if m in ("mneg", "msub"):
        return f"MSUB{width}rrr"
    if m in ("smull", "umull", "smaddl", "umaddl"):
        return f"{m[0].upper()}MADDLrrr"
    if m in ("smnegl", "umnegl", "smsubl", "umsubl"):
        return f"{m[0].upper()}MSUBLrrr"
    if m in ("smulh", "umulh"):
        return f"{m.upper()}rr"
    if m in ("sdiv", "udiv"):
        return f"{m.upper()}{width}r"
    if m.startswith("crc32"):
        return f"{m.upper()}rr"
    return None


def _branch(m: str):
    if m.startswith(("b.", "bc.")):
        return "Bcc"
    if m in ("cbz", "cbnz", "tbz", "tbnz"):
        return f"{m.upper()}{'X' if m.startswith('c') else 'W'}"
    return m.upper()


def _vector_suffix(arrangement: str, floating: bool) -> str:
    match = re.match(r"(\d*)([bhsdq])", arrangement or "")
    if not match:
        return "v"
    lanes, size = match.groups()
    return f"v{lanes or 1}{'f' if floating else 'i'}{_ELEMENT_BITS[size]}"


def _fp_or_simd(i):
    m, ops = i.mnemonic, [o.lower() for o in i.operands]
    if not ops:
        return None
    dst, src = _kind(ops[0]), _kind(ops[1]) if len(ops) > 1 else ""
    upper = m.upper()

    # transfers between the register files
    if m in ("fmov", "mov", "dup", "umov", "smov", "ins") and len(ops) == 2:
        if m == "fmov" and ".d[1]" in ops[0]:
            return "FMOVDXHighr"
        if m == "fmov" and ".d[1]" in ops[1]:
            return "FMOVXDHighr"
        if m == "fmov" and dst in "hsd" and src in "wx":
            return f"FMOV{dst.upper()}{src.upper()}r"
        if m == "fmov" and dst in "wx" and src in "hsd":
            return f"FMOV{dst.upper()}{src.upper()}r"
        lane = re.search(r"\.([bhsd])\[\d+\]", ops[1])
        if dst in "wx" and lane:
            return f"{'SMOV' if m == 'smov' else 'UMOV'}vi{_ELEMENT_BITS[lane[1]]}"
        into = re.search(r"\.([bhsd])\[\d+\]", ops[0])
        if into:
            return f"INSvi{_ELEMENT_BITS[into[1]]}{'gpr' if src in 'wx' else 'lane'}"
        if m == "dup" and dst == "v":
            return f"DUP{_vector_suffix(i.arrangement, False)}{'gpr' if src in 'wx' else 'lane'}"
    if m in ("scvtf", "ucvtf") and dst in "hsd" and src in "wx":
        return f"{upper}U{src.upper()}{dst.upper()}ri"
    if m.startswith(("fcvta", "fcvtm", "fcvtn", "fcvtp", "fcvtz")) and dst in "wx" and src in "hsd":
        return f"{upper}U{dst.upper()}{src.upper()}r"

    if m.startswith("aes"):
        return f"{upper}rr"
    if m.startswith("sha"):
        return f"{upper}rr"
    if m.startswith("sm4"):
        return upper
    if m in ("smmla", "ummla", "usmmla", "bfmmla"):
        return upper
    if m in ("sdot", "udot", "usdot", "sudot", "bfdot"):
        return f"{upper}v16i8"
    if m in ("tbl", "tbx"):
        return f"{upper}v{i.arrangement or '16b'}".replace("16b", "16i8").replace("8b", "8i8") \
            + _COUNT[len(parser._regs_in(ops[1]))]
    if m in ("pmull", "pmull2"):
        return f"{upper}v1i64"
    if m in ("sxtl", "sxtl2", "uxtl", "uxtl2"):
        upper = f"{m[0].upper()}SHLL{'2' if m.endswith('2') else ''}"

    floating = m.startswith("f") or m in ("scvtf", "ucvtf")
    if dst == "v" or i.arrangement:
        if m == "mvn":
            upper = "NOT"
        return f"{upper}{_vector_suffix(i.arrangement, floating)}"
    # scalar floating point
    letter = dst.upper()
    if m in ("fmadd", "fmsub", "fnmadd", "fnmsub", "fcsel"):
        return f"{upper}{letter}rrr"
    if m in ("fadd", "fsub", "fmul", "fnmul", "fdiv", "fmax", "fmin", "fmaxnm", "fminnm"):
        return f"{upper}{letter}rr"
    if m in ("fcmp", "fcmpe", "fccmp", "fccmpe"):
        return f"{upper}{letter}r{'r' if parser._reg(ops[1]) else 'i'}"
    if m == "fcvt":
        return f"FCVT{letter}{src.upper()}r"
    if m == "fmov":
        return f"FMOV{letter}{'r' if parser._reg(ops[1]) else 'i'}"
    if m in ("fabs", "fneg", "fsqrt") or m.startswith("frint"):
        return f"{upper}{letter}r"
    return f"{upper}v1i{_ELEMENT_BITS.get(dst, 32)}"  # scalar SIMD forms such as FRECPE s0, s1


def opcode(i):
    """LLVM's name for this instruction, or None when it is not covered."""
    m = i.mnemonic
    if m == "nop" or m == "hint":
        return "HINT"
    if ATOMIC.match(m):
        return f"{m.upper()}{_width(i.operands[0])}"
    if pac := _PAC.match(m):
        kind, space, zero, key, _ = pac.groups()
        return f"{kind}{space}{zero}{key}".upper()
    if m in ("braa", "brab", "braaz", "brabz", "blraa", "blrab", "retaa", "retab", "xpaci", "xpacd", "pacga"):
        return m.upper()
    if i.is_branch:
        return _branch(m)
    if i.is_load or i.is_store:
        return _memory(i)
    if m in ("adr", "adrp"):
        return m.upper()
    if m == "movi" or m == "mvni":
        return f"{m.upper()}{_vector_suffix(i.arrangement, False)}"
    if any(parser._is_vector_operand(o) for o in i.operands):
        return _fp_or_simd(i)
    return _integer(i)


# ---- timing -----------------------------------------------------------------

def _from_llvm(name: str):
    try:
        write = resolve(table(), name)
    except KeyError:
        return None
    resources, release = write["resources"], write["release_at_cycles"]
    cycles = dict.fromkeys(resources, 0)
    # A resource listed twice is occupied twice. Assumption taken from LLVM unchecked: a shifted-register
    # ADD/SUB/logic op therefore holds one pipe for 4 cycles (1.5 per cycle overall, latency 2), which
    # looks low.
    for k, resource in enumerate(resources):
        cycles[resource] += release[k] if release else 1
    return {"latency": write["latency"], "uops": write["num_micro_ops"], "resources": tuple(cycles),
            "busy": max(cycles.values(), default=0)}


@functools.lru_cache(maxsize=None)
def lookup(name: str):
    """Timing for an LLVM opcode name, or None if neither LLVM nor the overrides know it."""
    entry = next((o for o in overrides() if re.match(o["match"], name)), None)
    values = _from_llvm(entry.get("like", name) if entry else name)
    if entry:
        values = values or {"latency": 1, "uops": 1, "resources": (), "busy": 1}
        for key in ("latency", "uops"):
            values[key] = entry.get(key, values[key])
        if "resources" in entry:
            values["resources"] = tuple(entry["resources"])
            values["busy"] = 1
        if entry.get("busy") == "latency":
            values["busy"] = values["latency"]
    if values is None:
        return None
    return Timing(name, source=entry["source"] if entry else "derived", **values)


def timing(instruction):
    name = opcode(instruction)
    return lookup(name) if name else None
