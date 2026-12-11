"""Oryon decode tags on top of the shared AArch64 parser: macro-fusion and rename elimination.

The shared parser tags for Apple cores. Its register-move, NOP and `b` tags hold for Oryon; its
zeroing idiom does not (`mov x, #0` takes an ALU here), and the fusion pairs are different.
"""
from simulators.frontend import aarch64_parser as parser

_AES_PARTNER = {"aese": "aesmc", "aesd": "aesimc"}


def _fusible_form(first, second) -> bool:
    """Operand-level conditions that the profile's mnemonic lists cannot express."""
    produced = first.dst_regs[0] if first.dst_regs else None
    if produced is None or produced not in second.src_regs:
        return False
    m, ops = second.mnemonic, [o.lower() for o in second.operands]
    if m == "add":  # 64-bit, immediate or :lo12: relocation
        return (len(ops) >= 3 and ops[0].startswith("x") and parser._reg(ops[1]) == produced
                and parser._reg(ops[2]) is None)
    if first.mnemonic in ("adr", "adrp"):  # unsigned-offset load/store using the address as its base
        return (second.writeback_reg is None and second.address_regs == [produced]
                and not ops[-1].replace(" ", "").split(",")[-1].startswith("#-"))
    if m in ("aesmc", "aesimc"):
        return _AES_PARTNER.get(first.mnemonic) == m and second.dst_regs == [produced]
    if m == "eor":
        return second.arrangement == "16b"
    return False


def tag(instructions: list, profile: dict, first_group: int = 0) -> int:
    """Retag one basic block in place. Returns the next free fusion group id."""
    for i in instructions:
        i.fusion_group = None
        if i.zero_cycle == "zero_idiom":
            i.zero_cycle = None
        if i.mnemonic in ("pmull", "pmull2"):
            i.instruction_class = "crypto_aes"  # the shared parser leaves these unclassified
    rules = profile["frontend"]["macro_fusion_rules"]
    group, k = first_group, 0
    while k + 1 < len(instructions):
        a, b = instructions[k], instructions[k + 1]
        if any(a.mnemonic in r["first"] and b.mnemonic in r["second"] for r in rules) and _fusible_form(a, b):
            a.fusion_group = b.fusion_group = group
            group += 1
            k += 1
        k += 1
    return group


def parse(asm: str, profile: dict) -> list:
    """Basic blocks as `aarch64_parser.parse_asm` returns them, with Oryon's tags."""
    blocks = parser.parse_asm(asm, profile)
    group = 0
    for block in blocks:
        group = tag(block.instructions, profile, group)
    return blocks
