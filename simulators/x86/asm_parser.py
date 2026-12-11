"""Parse Intel-syntax x86-64 assembly (clang -masm=intel) and pick out the loops.

    result = x86_compiler.compile_kernel(source, profile, syntax="intel")
    loop = hot_loop(parse(result.asm, profile), profile)

Instruction lengths and addresses come from assembling the selected block on its own, with its
first byte at offset 0: loop heads are assumed to be 32-byte aligned.
"""
import re
from dataclasses import dataclass, field

from simulators.x86 import uops_db, x86_compiler


class UnsupportedSyntax(ValueError):
    pass


@dataclass
class MemRef:
    base: str = None
    index: str = None
    scale: int = 1
    disp: int = 0
    symbol: str = None
    width: int = None  # bits; None for lea
    mode: str = "base_only"  # base_only | base_disp | sib_indexed | rip_relative


@dataclass
class Operand:
    kind: str  # R8 R16 R32 R64 XMM YMM ZMM K MEM IMM LABEL
    width: int = None
    reg: str = None  # as written
    value: int = None  # immediates
    text: str = ""


@dataclass
class X86Instruction:
    mnemonic: str
    operands: list
    raw_line: str
    line_no: int = 0
    prefixes: tuple = ()
    mem: MemRef = None
    is_load: bool = False
    is_store: bool = False
    is_branch: bool = False
    lcp: bool = False  # 66h prefix that changes the immediate's length
    offset: int = None
    length: int = None
    encoding: bytes = None
    record: dict = None  # uops.info row, or a stand-in built from the profile
    fallback: bool = False
    zero_idiom: bool = False
    data_reads: list = field(default_factory=list)
    addr_regs: list = field(default_factory=list)
    writes: list = field(default_factory=list)
    latency: dict = field(default_factory=dict)  # (read, written) -> cycles
    address_latency: dict = field(default_factory=dict)

    @property
    def reads(self) -> list:
        return list(dict.fromkeys(self.data_reads + self.addr_regs))

    @property
    def text(self) -> str:
        return " ".join(self.raw_line.split("#")[0].split())


@dataclass
class Block:
    label: str = None
    symbol: str = None
    instructions: list = field(default_factory=list)
    comments: list = field(default_factory=list)


@dataclass
class Loop:
    label: str
    symbol: str
    blocks: list
    depth: int = 0
    is_loop: bool = True

    @property
    def instructions(self) -> list:
        return [i for b in self.blocks for i in b.instructions]


_PREFIXES = ("lock", "rep", "repe", "repne", "repz", "repnz")
_WIDTHS = {"byte": 8, "word": 16, "dword": 32, "qword": 64, "tbyte": 80,
           "xmmword": 128, "ymmword": 256, "zmmword": 512}
_MEMORY = re.compile(r"^(?:(\w+) ptr )?(?:[a-z]s:)?\[(.*)\]$")
_DEPTH = re.compile(r"Loop Header: Depth=(\d+)")
_MEMBER = re.compile(r"in Loop: Header=(BB\w+) Depth=(\d+)")


def _integer(text: str):
    try:
        return int(text, 0)
    except ValueError:
        return None


def _memory(width_name, body) -> MemRef:
    mem = MemRef(width=_WIDTHS.get(width_name))
    for sign, term in re.findall(r"([+-]?)\s*([^+\-\s][^+\-]*)", body):
        term = term.strip()
        if "*" in term:
            left, right = (part.strip() for part in term.split("*"))
            name, scale = (right, left) if _integer(left) is not None else (left, right)
            mem.index, mem.scale = name.lower(), int(scale)
        elif uops_db.register(term):
            if mem.base is None:
                mem.base = term.lower()
            else:
                mem.index = term.lower()
        elif _integer(term) is not None:
            mem.disp += -_integer(term) if sign == "-" else _integer(term)
        else:
            mem.symbol = term
    if mem.base == "rip":
        mem.mode = "rip_relative"
    elif mem.index:
        mem.mode = "sib_indexed"
    elif mem.disp or mem.symbol:
        mem.mode = "base_disp"
    return mem


def _split(text: str) -> list:
    parts, depth, current = [], 0, ""
    for char in text:
        depth += (char in "[{") - (char in "]}")
        if char == "," and depth == 0:
            parts.append(current.strip())
            current = ""
        else:
            current += char
    return [p for p in parts + [current.strip()] if p]


def parse_instruction(line: str, line_no: int = 0) -> X86Instruction:
    """Syntax only; `uops_db.annotate` adds timing, reads and writes."""
    code = line.split("#")[0].strip()
    if re.search(r"%[a-z]", code):
        raise UnsupportedSyntax("AT&T syntax: compile with syntax='intel'")
    words, prefixes = code.split(None, 1), []
    while words[0].lower() in _PREFIXES and len(words) > 1:
        prefixes.append(words[0].lower())
        words = words[1].split(None, 1)
    mnemonic = words[0].lower()
    instruction = X86Instruction(mnemonic=mnemonic, operands=[], raw_line=line, line_no=line_no,
                                 prefixes=tuple(prefixes), is_branch=mnemonic.startswith("j"))
    for text in _split(words[1] if len(words) > 1 else ""):
        bare = re.sub(r"\s*\{[^}]*\}", "", text).strip()  # AVX-512 mask and broadcast decorators
        memory = _MEMORY.match(bare)
        found = uops_db.register(bare)
        if memory:
            instruction.mem = _memory(memory.group(1), memory.group(2))
            operand = Operand("MEM", instruction.mem.width, text=text)
        elif found:
            operand = Operand(found[1], found[2], reg=bare.lower(), text=text)
        elif instruction.is_branch:
            operand = Operand("LABEL", text=text)
        else:
            operand = Operand("IMM", value=_integer(bare), text=text)
        instruction.operands.append(operand)

    if instruction.mem and mnemonic not in ("lea", "nop"):
        destination = instruction.operands[0].kind == "MEM"
        reads_only = mnemonic in ("cmp", "test", "push", "idiv", "div", "mul", "imul", "jmp")
        instruction.is_store = destination and not reads_only
        instruction.is_load = not destination or reads_only or "mov" not in mnemonic
    wide16 = any(o.width == 16 and o.kind in ("R16", "MEM") for o in instruction.operands)
    instruction.lcp = wide16 and any(o.kind == "IMM" and o.value is not None and not -128 <= o.value < 128
                                     for o in instruction.operands)
    return instruction


def parse(asm: str, profile: dict) -> list:
    """Basic blocks of a whole assembly file, instructions annotated from the profile's table."""
    if ".att_syntax" in asm:
        raise UnsupportedSyntax("AT&T syntax: compile with syntax='intel'")
    blocks, block, symbol = [], Block(), None
    for number, line in enumerate(asm.splitlines(), 1):
        code, _, comment = line.partition("#")
        code = code.strip()
        label = re.match(r"^([^\s:]+):$", code)
        if label:
            name = label.group(1)
            if not name.startswith((".L", "L")):
                symbol = name
            elif not name.startswith((".LBB", "LBB")) and not name[2:3].isdigit() and "_" not in name:
                continue  # temporary labels such as .Lfunc_end0
            if block.instructions or block.label:
                blocks.append(block)
            block = Block(name, symbol, comments=[comment] if comment else [])
        elif not code:
            if comment and not block.instructions:
                block.comments.append(comment)
            if comment.strip().startswith("%bb.") and block.instructions:
                blocks.append(block)
                block = Block(symbol=symbol)
        elif code.startswith("."):
            continue
        else:
            instruction = parse_instruction(line, number)
            block.instructions.append(instruction)
            if instruction.is_branch or instruction.mnemonic == "ret":
                blocks.append(block)
                block = Block(symbol=symbol)
    if block.instructions or block.label:
        blocks.append(block)
    for each in blocks:
        for instruction in each.instructions:
            if instruction.mnemonic not in ("call", "ret", "syscall"):
                uops_db.annotate(instruction, profile)
    return blocks


def _reaches(blocks: list, position: dict, start: int, end: int) -> bool:
    """Can control flow from block `start` to block `end` without leaving that range?"""
    seen, todo = set(), [start]
    while todo:
        k = todo.pop()
        if k == end:
            return True
        if k in seen or not start <= k <= end:
            continue
        seen.add(k)
        last = blocks[k].instructions[-1] if blocks[k].instructions else None
        if last is None or not (last.is_branch or last.mnemonic == "ret"):
            todo.append(k + 1)
        elif last.is_branch:
            if last.operands and last.operands[-1].text in position:
                todo.append(position[last.operands[-1].text])
            if last.mnemonic != "jmp":
                todo.append(k + 1)
    return False


def find_loops(blocks: list) -> list:
    """Loops closed by a backward branch, hottest first (nesting depth, then vector work)."""
    position = {b.label: k for k, b in enumerate(blocks) if b.label}
    loops = {}
    for k, block in enumerate(blocks):
        if not block.instructions or not block.instructions[-1].is_branch:
            continue
        target = block.instructions[-1].operands[-1].text if block.instructions[-1].operands else None
        start = position.get(target)
        if start is None or start > k or blocks[start].symbol != block.symbol:
            continue
        if not _reaches(blocks, position, start, k):
            continue  # a backward jump to shared exit code
        head = blocks[start]
        depth = max((int(m.group(1)) for c in head.comments if (m := _DEPTH.search(c))), default=0)
        # Rotated layout: the latch is placed above its header, so the target is not the header.
        inside = {(b.label or "").lstrip(".L") for b in blocks[start:k + 1]}
        depth = max([depth] + [int(m[2]) for c in head.comments
                               if (m := _MEMBER.search(c)) and m[1] in inside])
        body = [b for b in blocks[start:k + 1] if not (b.instructions and b.instructions[-1].mnemonic == "ret")]
        loops[start] = Loop(head.label, head.symbol, body, depth)  # widest back edge wins

    def heat(loop):
        vector = sum(any(o.kind in uops_db.VECTOR_KINDS for o in i.operands) for i in loop.instructions)
        return loop.depth, vector, len(loop.instructions)

    return sorted(loops.values(), key=heat, reverse=True)


def encode(loop: Loop, profile: dict) -> Loop:
    """Set each instruction's offset, length and bytes by assembling the block by itself."""
    lines, labels, targets = [], set(), set()
    for block in loop.blocks:
        if block.label:
            lines.append(f"{block.label}:")
            labels.add(block.label)
        for instruction in block.instructions:
            lines.append(instruction.text)
            if instruction.is_branch and instruction.operands[-1].kind == "LABEL":
                targets.add(instruction.operands[-1].text)
    constants = {i.mem.symbol for i in loop.instructions if i.mem and i.mem.symbol}
    # Targets outside the block (and constant-pool labels) are defined after it.
    lines += [f"{t}:" for t in sorted((targets | constants) - labels)]
    encoded = x86_compiler.assemble("\n".join(lines) + "\n")
    if len(encoded) != len(loop.instructions):
        raise x86_compiler.CompileError(
            f"assembled {len(encoded)} instructions from a block of {len(loop.instructions)}")
    for instruction, (offset, encoding, _) in zip(loop.instructions, encoded):
        instruction.offset, instruction.encoding, instruction.length = offset, encoding, len(encoding)
        instruction.lcp = instruction.lcp and 0x66 in encoding[:4]
        if instruction.is_branch:
            uops_db.annotate(instruction, profile)  # rel8 or rel32 is now known
    return loop


def hot_loop(blocks: list, profile: dict):
    """The hottest loop, encoded, or None."""
    loops = find_loops(blocks)
    return encode(loops[0], profile) if loops else None


def straight_line(blocks: list, profile: dict, symbol: str = None) -> Loop:
    """The longest branch-free block (of `symbol`, if given), for unrolled throughput."""
    candidates = []
    for block in blocks:
        body = [i for i in block.instructions if not i.is_branch and i.mnemonic != "ret"]
        if body and (symbol is None or block.symbol == symbol):
            candidates.append(Block(block.label, block.symbol, body, block.comments))
    if not candidates:
        raise ValueError("no straight-line block found")
    block = max(candidates, key=lambda b: len(b.instructions))
    return encode(Loop(block.label, block.symbol, [block], is_loop=False), profile)
