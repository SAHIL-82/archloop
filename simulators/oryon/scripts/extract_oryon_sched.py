#!/usr/bin/env python3
"""Turn LLVM's AArch64SchedOryon.td into one JSON table.

    python3 -I simulators/oryon/scripts/extract_oryon_sched.py \\
        --td simulators/oryon/data/llvm/AArch64SchedOryon.td --out simulators/oryon/data/sched

Output depends only on the .td: same input, same bytes. This is not a TableGen interpreter; it reads
the constructs this one file uses and fails if a definition of those kinds is left unparsed.

`resources.*.super` is the value TableGen keeps; a `let Super` repeated in one body overrides the
earlier one, and `super_declared` lists them all. `writes.*.release_at_cycles` is null when every
listed resource is held for one cycle. `inst_rw` keeps the file order.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

SOURCE_FILE = "llvm/lib/Target/AArch64/AArch64SchedOryon.td"
SCHEMA_VERSION = 1

_BODY = r"\s*(?:\{(?P<body>[^{}]*)\}|;)"
_RESOURCE = re.compile(r"\bdef\s+(?P<name>\w+)\s*:\s*ProcResource<(?P<units>\d+)>" + _BODY)
_GROUP = re.compile(r"\bdef\s+(?P<name>\w+)\s*:\s*ProcResGroup<\[(?P<members>[^\]]*)\]>" + _BODY)
_WRITE = re.compile(r"\bdef\s+(?P<name>\w+)\s*:\s*SchedWriteRes<\[(?P<resources>[^\]]*)\]>" + _BODY)
_INST_RW = re.compile(r"\bdef\s*:\s*InstRW<\[(?P<writes>[^\]]*)\],\s*\((?P<kind>instrs|instregex)\b(?P<args>.*?)\)>\s*;",
                      re.S)
_MODEL = re.compile(r"\bdef\s+OryonModel\s*:\s*SchedMachineModel\s*\{(?P<body>.*?)\n\}", re.S)


def strip_comments(text: str) -> str:
    return re.sub(r"//[^\n]*|/\*.*?\*/", "", text, flags=re.S)


def _lets(body: str) -> list:
    return [(k, v.strip()) for k, v in re.findall(r"\blet\s+(\w+)\s*=\s*([^;]+);", body or "")]


def _names(text: str) -> list:
    return [t.strip() for t in text.split(",") if t.strip()]


def _complete(pattern, marker: str, text: str) -> list:
    found = list(pattern.finditer(text))
    expected = len(re.findall(marker, text))
    if len(found) != expected:
        raise ValueError(f"parsed {len(found)} of {expected} definitions matching {marker!r}")
    return found


def parse(td_text: str) -> dict:
    text = strip_comments(td_text)
    model_match = _MODEL.search(text)
    if not model_match:
        raise ValueError("OryonModel not found")
    model = {k: int(v) for k, v in _lets(model_match["body"]) if v.isdigit()}

    resources = {}
    for m in _complete(_RESOURCE, r":\s*ProcResource<", text):
        supers = [v for k, v in _lets(m["body"]) if k == "Super"]
        resources[m["name"]] = {"units": int(m["units"]), "super": supers[-1] if supers else None,
                                "super_declared": supers}

    groups = {}
    for m in _complete(_GROUP, r":\s*ProcResGroup<", text):
        lets = dict(_lets(m["body"]))
        groups[m["name"]] = {"members": _names(m["members"]),
                             "buffer_size": int(lets["BufferSize"]) if "BufferSize" in lets else None}

    writes = {}
    for m in _complete(_WRITE, r":\s*SchedWriteRes<", text):
        lets = dict(_lets(m["body"]))
        unknown = set(lets) - {"Latency", "NumMicroOps", "ReleaseAtCycles"}
        if unknown:
            raise ValueError(f"{m['name']}: unhandled fields {sorted(unknown)}")
        release = lets.get("ReleaseAtCycles")
        writes[m["name"]] = {  # defaults are TableGen's: Latency 1, NumMicroOps 1
            "resources": _names(m["resources"]),
            "latency": int(lets.get("Latency", 1)),
            "num_micro_ops": int(lets.get("NumMicroOps", 1)),
            "release_at_cycles": [int(x) for x in _names(release.strip("[]"))] if release else None,
        }

    inst_rw = []
    for m in _complete(_INST_RW, r"\bInstRW<", text):
        patterns = (re.findall(r'"([^"]*)"', m["args"]) if m["kind"] == "instregex" else _names(m["args"]))
        used = _names(m["writes"])
        missing = [w for w in used if w not in writes]
        if missing:
            raise ValueError(f"InstRW refers to unknown writes {missing}")
        inst_rw.append({"writes": used, "kind": m["kind"], "patterns": patterns})

    known = set(resources) | set(groups)
    for name, entry in list(writes.items()) + list(groups.items()):
        missing = [r for r in entry.get("resources", entry.get("members", [])) if r not in known]
        if missing:
            raise ValueError(f"{name}: unknown resources {missing}")

    return {"model": model, "resources": resources, "groups": groups, "writes": writes, "inst_rw": inst_rw}


def resolve(table: dict, opcode: str) -> dict:
    """The write that `InstRW` assigns to an LLVM opcode name such as FMLAv4f32."""
    for kind in ("instrs", "instregex"):  # an explicit listing beats a regex
        names = {entry["writes"][0] for entry in table["inst_rw"] if entry["kind"] == kind
                 and any(p == opcode if kind == "instrs" else re.match(p, opcode) for p in entry["patterns"])}
        if len(names) > 1:
            raise KeyError(f"{opcode}: several writes match: {sorted(names)}")
        if names:
            name = names.pop()
            return {"write": name, **table["writes"][name]}
    raise KeyError(f"{opcode}: no InstRW entry")


def build(raw: bytes) -> bytes:
    document = {"schema_version": SCHEMA_VERSION, "source_file": SOURCE_FILE,
                "source_sha256": hashlib.sha256(raw).hexdigest(), **parse(raw.decode("utf-8"))}
    return (json.dumps(document, indent=1, sort_keys=True) + "\n").encode()


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--td", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="output directory")
    args = parser.parse_args(argv)
    data = build(args.td.read_bytes())
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "oryon_1.json").write_bytes(data)
    print(f"wrote {args.out / 'oryon_1.json'} ({len(data)} bytes)")


if __name__ == "__main__":
    main()
