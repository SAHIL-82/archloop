#!/usr/bin/env python3
"""Turn uops.info's instructions.xml into one compact table per microarchitecture.

    curl --fail -o simulators/x86/data/raw/instructions.xml https://uops.info/instructions.xml
    python3 -I simulators/x86/scripts/extract_uops_tables.py \\
        --xml simulators/x86/data/raw/instructions.xml --out simulators/x86/data/uops

Output is <ARCH>.json.gz and depends only on the XML: same input, same bytes.
Only hardware measurements are kept (IACA and vendor-doc entries are ignored). Instruction
variants never measured on an architecture are absent from its table.

Record fields: string (unique key), mnemonic, iform, extension, isa_set, operands, width_bits,
tp_loop, tp_unrolled (reciprocal throughput, cycles), uops (executed), uops_retire_slots
(fused domain; Intel only), uops_mite, uops_ms, msrom, ports ("1*p01+1*p23"), port_uops,
div_cycles, complex_decoder, simple_decoders, latency (per operand pair), lat_min / lat_max
(register-to-register only; address and memory paths stay in `latency`), unlaminated (Intel:
indexed form takes more retire slots than the base form), indexed / same_reg (same measurement
fields for those operand choices), operand_info (what latency start/end index), macro_fusible
(conditional jumps this instruction fuses with). null means uops.info does not give the value.
"""
import argparse
import gzip
import hashlib
import io
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

SOURCE_URL = "https://uops.info/instructions.xml"
DEFAULT_ARCHS = ("SKL", "SKX", "ADL-P", "ZEN4", "ZEN5")
SCHEMA_VERSION = 2
MEASURES = {
    "tp_loop": "TP_loop", "tp_unrolled": "TP_unrolled", "uops": "uops",
    "uops_retire_slots": "uops_retire_slots", "uops_mite": "uops_MITE", "uops_ms": "uops_MS",
    "div_cycles": "div_cycles", "complex_decoder": "complex_decoder",
    "simple_decoders": "available_simple_decoders",
}


def number(text):
    if text is None:
        return None
    value = float(text)
    return int(value) if value.is_integer() and "." not in text else value


def port_uops(ports):
    """'1*p01+2*p23' -> {'p01': 1, 'p23': 2}."""
    if not ports:
        return None
    result = {}
    for term in ports.split("+"):
        count, _, group = term.partition("*")
        result[group] = result.get(group, 0) + int(count)
    return result


def measure(attrs, suffix=""):
    out = {key: number(attrs.get(name + suffix)) for key, name in MEASURES.items()}
    out["ports"] = attrs.get("ports" + suffix)
    out["port_uops"] = port_uops(out["ports"])
    return out


def latencies(measurement):
    entries = []
    for node in measurement.findall("latency"):
        entry = {"start": int(node.get("start_op")), "end": int(node.get("target_op"))}
        for name, text in node.attrib.items():
            if name in ("start_op", "target_op"):
                continue
            entry[name] = True if name.endswith("_is_upper_bound") else number(text)
        entries.append(entry)
    return sorted(entries, key=lambda e: (e["start"], e["end"]))


def operand_info(instruction):
    """Operand descriptors; `idx` is what latency `start` / `end` refer to."""
    out = []
    for node in instruction.findall("operand"):
        text = (node.text or "").strip()
        out.append({
            "idx": int(node.get("idx", 0)), "type": node.get("type"),
            "r": node.get("r") == "1", "w": node.get("w") == "1",
            "width": int(node.get("width")) if node.get("width") else None,
            "suppressed": node.get("suppressed") == "1",
            "fixed_reg": text if text and "," not in text and node.get("type") == "reg" else None,
        })
    return out


def record(instruction, measurement):
    string = instruction.get("string")
    operands = re.search(r"\((.*)\)\s*$", string)
    widths = [int(o.get("width")) for o in instruction.findall("operand")
              if o.get("width") and o.get("suppressed") != "1"]
    out = {
        "string": string,
        "mnemonic": instruction.get("asm"),
        "iform": instruction.get("iform"),
        "extension": instruction.get("extension"),
        "isa_set": instruction.get("isa-set"),
        "operands": [o.strip() for o in operands.group(1).split(",")] if operands else [],
        "width_bits": max(widths) if widths else None,
        **measure(measurement.attrib),
        "latency": latencies(measurement),
        "operand_info": operand_info(instruction),
        "macro_fusible": sorted(filter(None, measurement.get("macro_fusible", "").split(";"))),
    }
    out["msrom"] = None if out["uops_ms"] is None else out["uops_ms"] > 0
    reg = [e[k] for e in out["latency"] for k in ("cycles", "min_cycles", "max_cycles") if k in e]
    out["lat_min"] = min(reg) if reg else None
    out["lat_max"] = max(reg) if reg else None
    for variant in ("indexed", "same_reg"):
        suffix = f"_{variant}"
        out[variant] = measure(measurement.attrib, suffix) if f"uops{suffix}" in measurement.attrib else None
    base, indexed = out["uops_retire_slots"], (out["indexed"] or {}).get("uops_retire_slots")
    out["unlaminated"] = None if base is None or indexed is None else indexed > base
    return out


def extract(xml_path, archs):
    """Return (xml root attributes, {arch: [records]}), streaming the file."""
    tables = {arch: [] for arch in archs}
    context = ET.iterparse(xml_path, events=("start", "end"))
    _, root = next(context)
    for event, node in context:
        if event != "end" or node.tag != "instruction":
            continue
        for arch_node in node.findall("architecture"):
            arch = arch_node.get("name")
            measurement = arch_node.find("measurement")
            if arch in tables and measurement is not None:
                tables[arch].append(record(node, measurement))
        node.clear()
    return dict(root.attrib), tables


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_table(path, payload):
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    buffer = io.BytesIO()
    with gzip.GzipFile(filename="", fileobj=buffer, mode="wb", compresslevel=9, mtime=0) as handle:
        handle.write(text.encode())
    path.write_bytes(buffer.getvalue())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--xml", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--archs", nargs="+", default=list(DEFAULT_ARCHS))
    args = parser.parse_args(argv)

    root, tables = extract(args.xml, args.archs)
    empty = [arch for arch, rows in tables.items() if not rows]
    if empty:
        raise SystemExit(f"no measurements for {', '.join(empty)}; is the XML complete?")
    source = {"url": SOURCE_URL, "sha256": sha256(args.xml), **root}
    args.out.mkdir(parents=True, exist_ok=True)
    for arch, rows in tables.items():
        rows.sort(key=lambda r: (r["mnemonic"], r["string"], r["iform"]))
        path = args.out / f"{arch}.json.gz"
        write_table(path, {"schema_version": SCHEMA_VERSION, "arch": arch, "source": source,
                           "instructions": rows})
        print(f"{path}: {len(rows)} instructions, {path.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
