"""Addresses for the Oryon memory model, and the checks that need them.

Compiled loops carry no addresses. They are either synthesized from the loop's induction variables
(`engine.trace_gen.symbolic_trace`, nothing is run) or supplied per instruction. Where arrays sit
relative to each other decides 16 KB aliasing and cannot be synthesized, so it is a `layout` choice.
"""
from collections import Counter

from simulators.engine import model, trace_gen
from simulators.oryon.backend import OryonBackEnd

HAZARD = "L1D_16KB_WAY_STRIDE"
_ALIGN = 16 * 1024
_SCRATCH = 1 << 40  # for accesses with no derivable address (literal loads)


def placement(layout):
    """`staggered`, `aligned_16k` or {base register: byte offset} -> `symbolic_trace` placement."""
    if layout not in ("staggered", "aligned_16k") and not isinstance(layout, dict):
        raise ValueError("layout must be 'staggered', 'aligned_16k' or {register: byte offset}")

    def place(number, registers, size):
        if layout == "staggered":  # packed back to back with one line of padding, so none is invented
            return _ALIGN + number * (size + 64)
        base = (number + 1) * (size // _ALIGN + 2) * _ALIGN
        if layout == "aligned_16k":
            return base
        return base + next((layout[r] for r in registers if r in layout), 0)

    return place


def _from_addresses(uops: list, addresses: dict):
    """{instruction index: [address per iteration]} -> a trace over uop indices."""
    by_uop = {}
    for uop in uops:
        if uop.slots and (uop.is_load or uop.is_store):
            for k in range(len(uop.instructions)):
                if uop.pc // 4 + k in addresses:
                    by_uop[uop.index] = addresses[uop.pc // 4 + k]
    missing = [u.text for u in uops if (u.is_load or u.is_store) and u.index not in by_uop]
    if missing:
        raise trace_gen.TraceUnknown(f"no addresses given for: {missing[0]}")
    return trace_gen.list_trace(uops, by_uop)


def build(loop, profile: dict, working_set_bytes: int = None, layout="staggered", addresses: dict = None):
    """(trace over the cracked uops the back end will run, footprint in bytes)."""
    instructions = getattr(loop, "instructions", loop)
    uops = model.build_uops(instructions, profile)
    if addresses:
        base = _from_addresses(uops, addresses)
        footprint = 64 * len({a // 64 for values in addresses.values() for a in values})
    elif working_set_bytes:
        base = trace_gen.symbolic_trace(loop, profile, working_set_bytes, place=placement(layout))
        footprint = working_set_bytes
    else:
        raise ValueError("the memory model needs working_set_bytes or addresses")

    back_end = OryonBackEnd(profile)
    cracked = back_end.expand(uops)
    known = {site for site, _, _ in base.sites}

    def address(index, iteration):
        original, offset = back_end.origin[index]
        return base.address(original, iteration) + offset if original in known else _SCRATCH

    sites = [(u.index, u.read_bytes + u.write_bytes, u.is_store) for u in cracked if u.is_load or u.is_store]
    return trace_gen.AddressTrace(sites, base.period, address, base.line_step), footprint


def _crowded(lines: set, sets: int = 256) -> int:
    """Most distinct lines that fall in one L1 set."""
    return max(Counter(line % sets for line in lines).values(), default=0)


def hazards(trace, ways: int = 6) -> list:
    """[HAZARD] when `ways` or more lines in flight together, or successive lines of one access, share a set."""
    together = any(_crowded({trace.address(site, k) // 64 for site, _, _ in trace.sites}) >= ways
                   for k in range(0, 64, 7))
    strided = any(_crowded({trace.address(site, k) // 64 for k in range(2 * ways)}) >= ways
                  for site, _, _ in trace.sites)
    return [HAZARD] if together or strided else []


def stream_count(loop) -> int:
    """Distinct base registers of the loop's loads and stores."""
    return len({i.address_regs[0] for i in getattr(loop, "instructions", loop)
                if (i.is_load or i.is_store) and i.address_regs})


def pointer_chasing(loop) -> bool:
    """A load address that depends on a value loaded in the loop."""
    instructions = getattr(loop, "instructions", loop)
    loaded = {r for i in instructions if i.is_load for r in i.dst_regs if r != i.writeback_reg}
    for i in instructions:  # one pass of integer propagation, e.g. `add x2, x1, x0` then `ldr .., [x2]`
        if not i.is_load and loaded & set(i.src_regs):
            loaded |= {r for r in i.dst_regs if r.startswith("x") and r != i.writeback_reg}
    return any(i.is_load and loaded & set(i.address_regs) for i in instructions)
