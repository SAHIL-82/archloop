"""Parse Clang-emitted AArch64 assembly (Mach-O or ELF, Apple or generic NEON syntax).

Registers in dst_regs/src_regs are normalised: x/w -> "xN", b/h/s/d/q/v -> "vN",
plus "sp" and "nzcv". The zero register creates no dependency and is omitted.
"""
import re
from dataclasses import asdict, dataclass, field

APPLE_FUSION_RULES = (
    {"first": ["cmp", "cmn", "subs", "adds", "tst", "ands"], "second": ["b.cond"], "condition": "adjacent"},
    {"first": ["sub"], "second": ["cbz", "cbnz"], "condition": "same_register"},
    {"first": ["aese"], "second": ["aesmc"], "condition": "same_register"},
)


@dataclass
class Instruction:
    mnemonic: str
    operands: list
    raw_line: str
    line_no: int = 0
    arrangement: str = None
    dst_regs: list = field(default_factory=list)
    src_regs: list = field(default_factory=list)
    is_memory: bool = False
    is_load: bool = False
    is_store: bool = False
    is_branch: bool = False
    is_shifted_operand: bool = False
    is_flag_setter: bool = False
    instruction_class: str = "unknown"
    fusion_group: int = None
    zero_cycle: str = None
    address_regs: list = field(default_factory=list)
    writeback_reg: str = None
    accumulator_reg: str = None  # the addend of a multiply-accumulate
    access_bytes: int = 0  # total memory bytes moved
    dst_bits: dict = field(default_factory=dict)  # register -> width written

    def to_dict(self):
        return asdict(self)


@dataclass
class BasicBlock:
    label: str = None
    symbol: str = None  # enclosing function, Darwin leading "_" removed
    instructions: list = field(default_factory=list)
    comments: list = field(default_factory=list)


@dataclass
class Loop:
    label: str
    symbol: str
    blocks: list
    depth: int  # from Clang's "Loop Header: Depth=N" comment, 0 if absent

    @property
    def instructions(self):
        return [i for b in self.blocks for i in b.instructions]


# ---- operand helpers --------------------------------------------------------

_GPR = re.compile(r"^([xw])(\d|[12]\d|30)$")
_VEC = re.compile(r"^([vqdshb])(\d|[12]\d|3[01])(?:\.\w+)?(?:\[\d+\])?$")
_LABEL = re.compile(r'^("[^"]+"|[A-Za-z_.$][\w.$]*):(.*)$')
_DEPTH = re.compile(r"Loop Header: Depth=(\d+)")


def _reg(token: str):
    """Normalised register name, "zr" for the zero register, or None."""
    t = token.strip().lower()
    if t in ("sp", "wsp"):
        return "sp"
    if t in ("xzr", "wzr"):
        return "zr"
    if t in ("fp", "lr"):
        return "x29" if t == "fp" else "x30"
    if m := _GPR.match(t):
        return f"x{m.group(2)}"
    if m := _VEC.match(t):
        return f"v{m.group(2)}"
    return None


def _split_operands(text: str) -> list:
    out, depth, current = [], 0, ""
    for ch in text:
        depth += ch in "[{"
        depth -= ch in "]}"
        if ch == "," and depth == 0:
            out.append(current.strip())
            current = ""
        else:
            current += ch
    if current.strip():
        out.append(current.strip())
    return out


def _regs_in(operand: str) -> list:
    """All registers named by one operand (handles {v0, v1}, {v0.4s - v3.4s}, [x0, x1, lsl #3])."""
    if operand.startswith("{"):
        inner = operand[1:operand.index("}")]
        if "-" in inner:
            first, last = (int(_reg(p)[1:]) for p in inner.split("-"))
            return [f"v{n % 32}" for n in range(first, first + (last - first) % 32 + 1)]
        tokens = inner.split(",")
    elif operand.startswith("["):
        tokens = operand.strip("[]!").split(",")
    else:
        tokens = [operand]
    return [r for r in map(_reg, tokens) if r and r != "zr"]


def _is_vector_operand(operand: str) -> bool:
    t = operand.strip().lower().lstrip("{ ")
    return bool(re.match(r"^[vqdshb](\d|[12]\d|3[01])(?![\w])", t))


_WIDTH_BYTES = {"q": 16, "d": 8, "s": 4, "h": 2, "b": 1, "x": 8, "w": 4}


def _operand_bits(operand: str, arrangement: str) -> int:
    t = operand.strip().lower().lstrip("{ ")
    if t.startswith("v"):
        shape = re.match(r"v\d+\.(\d*)([bhsdq])", t)
        lanes, size = shape.groups() if shape else re.match(r"(\d*)([bhsdq])", arrangement or "16b").groups()
        return 8 * _WIDTH_BYTES[size] * int(lanes or 1)
    if t in ("sp", "fp", "lr", "xzr"):
        return 64
    return 8 * _WIDTH_BYTES.get(t[:1], 8)


def _access_bytes(i: "Instruction", data_operands: list) -> int:
    narrow = re.match(r"^(?:ld|st)(?:u|a|l|x|t|n)*r?s?([bhw])$", i.mnemonic)
    total = 0
    for operand in data_operands:
        count = len(_regs_in(operand)) if operand.startswith("{") else 1
        if narrow:
            size = {"b": 1, "h": 2, "w": 4}[narrow.group(1)]
        elif i.mnemonic == "ldpsw":
            size = 4
        else:
            size = _operand_bits(operand, i.arrangement) // 8
        total += size * count
    return total


# ---- decode -----------------------------------------------------------------

_FLAG_SETTERS = {"adds", "subs", "ands", "bics", "adcs", "sbcs", "negs", "cmp", "cmn", "tst", "ccmp", "ccmn",
                 "fcmp", "fcmpe", "fccmp", "fccmpe"}
_COMPARE_ONLY = {"cmp", "cmn", "tst", "ccmp", "ccmn", "fcmp", "fcmpe", "fccmp", "fccmpe"}
_FLAG_READERS = {"csel", "csinc", "csinv", "csneg", "cset", "csetm", "cinc", "cinv", "cneg", "fcsel", "ccmp",
                 "ccmn", "fccmp", "fccmpe", "adc", "adcs", "sbc", "sbcs"}
_ACCUMULATORS = {"fmla", "fmls", "fmlal", "fmlal2", "fmlsl", "fmlsl2", "mla", "mls", "sdot", "udot", "usdot",
                 "sudot", "bfdot", "bfmmla", "smmla", "ummla", "smlal", "smlal2", "umlal", "umlal2", "smlsl",
                 "smlsl2", "umlsl", "umlsl2", "sadalp", "uadalp", "saba", "uaba", "sabal", "sabal2", "uabal",
                 "uabal2", "ssra", "usra", "sqrdmlah", "bsl", "bit", "bif", "tbx", "aese", "aesd", "movk", "bfi",
                 "bfxil", "bfc", "ins", "sli", "sri", "xtn2", "sqxtn2", "uqxtn2", "sqxtun2", "shrn2", "rshrn2",
                 "fcvtn2", "fcvtxn2", "bfcvtn2"}
_UNCOND_OR_COND = {"b", "bl", "br", "blr", "ret", "cbz", "cbnz", "tbz", "tbnz", "braa", "brab", "braaz",
                   "brabz", "blraa", "blrab", "blraaz", "blrabz", "retaa", "retab"}
_CALLS = {"bl", "blr", "blraa", "blrab", "blraaz", "blrabz"}

_INT_ALU = {"add", "sub", "adds", "subs", "and", "ands", "orr", "eor", "bic", "bics", "orn", "eon", "mov", "movz",
            "movk", "movn", "adr", "adrp", "cmp", "cmn", "tst", "lsl", "lsr", "asr", "ror", "ubfm", "sbfm", "bfm",
            "ubfx", "sbfx", "ubfiz", "sbfiz", "bfi", "bfxil", "bfc", "extr", "sxtb", "sxth", "sxtw", "uxtb",
            "uxth", "neg", "negs", "mvn", "adc", "adcs", "sbc", "sbcs", "clz", "cls", "rbit", "rev", "rev16",
            "rev32"}
_INT_CSEL = {"csel", "csinc", "csinv", "csneg", "cset", "csetm", "cinc", "cinv", "cneg", "ccmp", "ccmn"}
_FP_ADD = {"fadd", "fsub", "faddp", "fabd", "fmax", "fmin", "fmaxnm", "fminnm", "fmaxp", "fminp", "fmaxv",
           "fminv", "fmaxnmp", "fminnmp", "fmaxnmv", "fminnmv"}
_FP_FMA = {"fmla", "fmls", "fmadd", "fmsub", "fnmadd", "fnmsub", "fmlal", "fmlal2", "fmlsl", "fmlsl2"}
_SIMD_INT_MUL = {"mul", "mla", "mls", "smull", "smull2", "umull", "umull2", "smlal", "smlal2", "umlal", "umlal2",
                 "smlsl", "smlsl2", "umlsl", "umlsl2", "sqdmulh", "sqrdmulh"}
_SIMD_LOGIC = {"and", "orr", "eor", "bic", "orn", "mvn", "not", "bsl", "bit", "bif", "mov", "movi", "mvni", "dup",
               "ins", "ext", "zip1", "zip2", "uzp1", "uzp2", "trn1", "trn2", "rev16", "rev32", "rev64", "tbl",
               "tbx"}
_SIMD_INT_ADD = {"add", "sub", "addp", "addv", "neg", "abs", "smax", "smin", "umax", "umin", "cmeq", "cmgt",
                 "cmge", "cmhi", "cmhs", "sqadd", "uqadd", "sqsub", "uqsub", "saddl", "saddl2", "uaddl", "uaddl2",
                 "saddw", "saddw2", "uaddw", "uaddw2", "ssubl", "usubl", "saddlp", "uaddlp", "sadalp", "uadalp",
                 "saddlv", "uaddlv", "shl", "sshr", "ushr", "sshl", "ushl", "ssra", "usra", "xtn", "xtn2",
                 "sxtl", "sxtl2", "uxtl", "uxtl2", "sshll", "sshll2", "ushll", "ushll2", "shrn", "shrn2", "cnt"}


def _classify(i: Instruction, vector: bool) -> str:
    m, ops = i.mnemonic, i.operands
    if i.is_load:
        return "load_pair" if m in ("ldp", "ldnp", "ldpsw", "ldxp", "ldaxp") else "load"
    if i.is_store:
        return "store_pair" if m in ("stp", "stnp", "stxp", "stlxp") else "store"
    if i.is_branch:
        return "branch_indirect" if m.startswith(("br", "blr", "ret")) else "branch"
    if m in ("nop", "hint"):
        return "nop"
    if m.startswith("aes"):
        return "crypto_aes"
    if m.startswith("crc32"):
        return "int_crc"

    # Transfers between the integer and SIMD register files.
    if m in ("fmov", "mov", "dup", "umov", "smov", "ins") and len(ops) >= 2:
        sides = {_is_vector_operand(o) for o in ops[:2] if _reg(o) or _is_vector_operand(o)}
        if sides == {True, False}:
            return "gpr_simd_xfer"

    if m in _FP_FMA:
        return "fp_fma"
    if m in _FP_ADD:
        return "fp_add"
    if m in ("fmul", "fnmul", "fmulx"):
        return "fp_mul"
    if m in ("fdiv", "fsqrt"):
        double = (i.arrangement or "").endswith("d") or ops[0].lower().startswith("d")
        return f"fp_{'div' if m == 'fdiv' else 'sqrt'}_{'d' if double else 's'}"
    if m in ("fcmp", "fcmpe", "fccmp", "fccmpe") or m.startswith(("fcm", "facg")):
        return "fp_compare"
    if m.startswith(("fcvt", "frint")) or m in ("scvtf", "ucvtf"):
        return "fp_convert"
    if m in ("fmov", "fneg", "fabs", "fcsel"):
        return "fp_move"
    if m in ("sdot", "udot", "usdot", "sudot", "bfdot"):
        return "simd_dot"

    if vector:
        if m in _SIMD_INT_MUL:
            return "simd_int_mul"
        if m in _SIMD_LOGIC:
            return "simd_logic"
        return "simd_int_add" if m in _SIMD_INT_ADD else "unknown"

    if m in ("mul", "mneg", "smull", "umull", "smulh", "umulh", "smnegl", "umnegl"):
        return "int_mul"
    if m in ("madd", "msub", "smaddl", "umaddl", "smsubl", "umsubl"):
        return "int_madd"
    if m in ("sdiv", "udiv"):
        return "int_div"
    if m in _INT_CSEL:
        return "int_csel"
    if m in _INT_ALU:
        return "int_alu_shifted" if i.is_shifted_operand else "int_alu"
    return "unknown"


def decode_instruction(line: str, line_no: int = 0) -> Instruction:
    code = re.split(r";|//", line, maxsplit=1)[0].strip()
    head, _, rest = code.replace("\t", " ").partition(" ")
    head = head.lower()
    arrangement = None
    if not head.startswith("b.") and "." in head:
        head, arrangement = head.split(".", 1)
    ops = _split_operands(rest.strip())
    if arrangement is None:
        found = next((m for o in ops if (m := re.match(r"^\{?\s*v\d+\.(\d*[bhsdq])", o.lower()))), None)
        arrangement = found.group(1) if found else None

    i = Instruction(mnemonic=head, operands=ops, raw_line=line.rstrip("\n"), line_no=line_no,
                    arrangement=arrangement)
    cond_branch = head.startswith(("b.", "bc."))
    i.is_branch = cond_branch or head in _UNCOND_OR_COND
    i.is_load = head.startswith(("ld", "prf")) and not head.startswith(("ldadd", "ldclr", "ldset", "ldeor"))
    i.is_store = head.startswith("st")
    i.is_memory = i.is_load or i.is_store or any(o.startswith("[") for o in ops)
    i.is_flag_setter = head in _FLAG_SETTERS
    i.is_shifted_operand = not i.is_memory and any(
        re.match(r"^(lsl|lsr|asr|ror|[su]xt[bhwx])\b", o.lower()) and _reg(ops[k - 1])
        for k, o in enumerate(ops) if k
    )

    dst, src = [], []
    mem_at = next((k for k, o in enumerate(ops) if o.startswith("[")), None)
    if i.is_branch:
        for o in ops:
            src += _regs_in(o)
        if head in _CALLS:
            dst.append("x30")
        if head.startswith("ret") and not ops:
            src.append("x30")
        if cond_branch:
            src.append("nzcv")
    elif i.is_memory and mem_at is not None:
        data = [r for o in ops[:mem_at] for r in _regs_in(o)]
        address = _regs_in(ops[mem_at])
        if i.is_store:
            if head.startswith(("stx", "stlx")):  # exclusive store: first reg is the status result
                dst, data = data[:1], data[1:]
            src += data
        else:
            dst += data
            if any("}[" in o for o in ops[:mem_at]):  # single-lane load keeps the other lanes
                src += data
        src += address
        i.address_regs = address
        i.access_bytes = _access_bytes(i, ops[:mem_at])
        post_index = ops[mem_at + 1:]
        if ops[mem_at].endswith("!") or post_index:
            dst += address[:1]
            i.writeback_reg = address[0] if address else None
            for o in post_index:
                src += _regs_in(o)
    elif ops:
        first = _regs_in(ops[0])
        rest_regs = [r for o in ops[1:] for r in _regs_in(o)]
        if head in _COMPARE_ONLY:
            src += first + rest_regs
        elif i.is_load:  # literal load
            dst += first
        else:
            dst += first
            src += rest_regs
            if head in _ACCUMULATORS or re.search(r"\[\d+\]$", ops[0]):  # reads old destination
                src += first
        if head in _FLAG_READERS:
            src.append("nzcv")
    if i.is_flag_setter:
        dst.append("nzcv")

    i.dst_regs = list(dict.fromkeys(dst))
    i.src_regs = list(dict.fromkeys(src))
    for operand in ops[:mem_at] if mem_at is not None else ops[:1]:
        for reg in _regs_in(operand):
            if reg in i.dst_regs:
                i.dst_bits[reg] = _operand_bits(operand, arrangement)
    if i.writeback_reg:
        i.dst_bits[i.writeback_reg] = 64
    if len(ops) == 4 and head in ("madd", "msub", "smaddl", "umaddl", "smsubl", "umsubl", "fmadd", "fmsub",
                                  "fnmadd", "fnmsub"):
        if _reg(ops[3]) not in [_reg(o) for o in ops[1:3]]:
            i.accumulator_reg = _reg(ops[3])
    elif head in _ACCUMULATORS and i.dst_regs:
        if i.dst_regs[0] not in [r for o in ops[1:] for r in _regs_in(o)]:
            i.accumulator_reg = i.dst_regs[0]
    i.instruction_class = _classify(i, any(_is_vector_operand(o) for o in ops))
    tag_zero_cycle(i)
    return i


# ---- tagging ----------------------------------------------------------------

def tag_zero_cycle(i: Instruction) -> str:
    """Apple rename-stage elimination. EOR/SUB x,x,x are deliberately NOT zeroing idioms."""
    m, ops = i.mnemonic, [o.lower() for o in i.operands]
    kind = None
    if m == "nop":
        kind = "nop"
    elif m == "b":
        kind = "branch"
    elif m in ("mov", "movz") and len(ops) == 2:
        dst, src = ops
        x_dst = re.fullmatch(r"x\d+", dst)
        if x_dst and re.fullmatch(r"#(0|0x0)", src):
            kind = "zero_idiom"
        elif m == "mov" and x_dst and re.fullmatch(r"x\d+", src):
            kind = "move_elim"
        elif m == "mov" and i.arrangement == "16b" and all(re.fullmatch(r"v\d+(\.16b)?", o) for o in ops):
            kind = "move_elim"
    i.zero_cycle = kind
    return kind


def _matches(i: Instruction, names) -> bool:
    return i.mnemonic in names or ("b.cond" in names and i.mnemonic.startswith("b."))


def tag_fusion(instructions: list, rules=APPLE_FUSION_RULES, first_group: int = 0) -> int:
    """Give both halves of each fused pair the same fusion_group. Returns the next free group id."""
    group, k = first_group, 0
    while k + 1 < len(instructions):
        a, b = instructions[k], instructions[k + 1]
        for rule in rules:
            if not (_matches(a, rule["first"]) and _matches(b, rule["second"])):
                continue
            if rule["condition"] == "same_register" and not set(a.dst_regs) & set(b.src_regs):
                continue
            a.fusion_group = b.fusion_group = group
            group += 1
            k += 1
            break
        k += 1
    return group


def count_dispatch_uops(instructions: list) -> int:
    """One slot per instruction, except that a fused pair shares one. Cracked uops are not modelled."""
    return len({("fused", i.fusion_group) if i.fusion_group is not None else ("solo", k)
                for k, i in enumerate(instructions)})


# ---- blocks and loops -------------------------------------------------------

def _is_local_label(label: str) -> bool:
    return label.startswith(("L", ".L", "l_", "lCPI", "lJTI", "ltmp"))


def parse_asm(asm: str, profile: dict = None) -> list:
    """Split assembly into basic blocks (at labels and after branches), with fusion tags applied."""
    rules = profile["frontend"]["macro_fusion_rules"] if profile else APPLE_FUSION_RULES
    blocks, current, symbol = [], BasicBlock(), None

    def flush(label=None):
        nonlocal current
        if current.instructions or current.label:
            blocks.append(current)
        current = BasicBlock(label=label, symbol=symbol)

    for line_no, raw in enumerate(asm.splitlines(), 1):
        parts = re.split(r";|//", raw, maxsplit=1)
        code, comment = parts[0].strip(), parts[1].strip() if len(parts) > 1 else ""
        if match := _LABEL.match(code):
            label, code = match.group(1).strip('"'), match.group(2).strip()
            if label.startswith(("Lloh", "Ltmp", "Lfunc", ".Ltmp", ".Lfunc")):
                label = None  # debug/linker-hint markers do not start a block
            else:
                if not _is_local_label(label):
                    symbol = label[1:] if label.startswith("_") else label
                flush(label)
        if comment and not current.instructions:
            current.comments.append(comment)
        if not code or code.startswith("."):  # directive
            continue
        instruction = decode_instruction(code, line_no)
        instruction.raw_line = raw.rstrip()
        current.instructions.append(instruction)
        if instruction.is_branch and instruction.mnemonic not in _CALLS:
            flush()
            current.symbol = symbol
    flush()

    group = 0
    for block in blocks:
        group = tag_fusion(block.instructions, rules, group)
    return blocks


def find_hot_loops(blocks: list) -> list:
    """Loops found by backward branches, hottest first (nesting depth, then vector work)."""
    position = {b.label: k for k, b in enumerate(blocks) if b.label}
    loops = {}
    for k, block in enumerate(blocks):
        if not block.instructions or not block.instructions[-1].is_branch:
            continue
        last = block.instructions[-1]
        start = position.get(last.operands[-1]) if last.operands else None
        if start is None or start > k or blocks[start].symbol != block.symbol:
            continue
        head = blocks[start]
        depth = max((int(m.group(1)) for c in head.comments if (m := _DEPTH.search(c))), default=0)
        loops[start] = Loop(head.label, head.symbol, blocks[start:k + 1], depth)  # widest back edge wins

    def heat(loop):
        vector = sum(any(r.startswith("v") for r in i.dst_regs + i.src_regs) for i in loop.instructions)
        return loop.depth, vector, len(loop.instructions)

    return sorted(loops.values(), key=heat, reverse=True)


def hot_loop(blocks: list):
    loops = find_hot_loops(blocks)
    return loops[0] if loops else None
