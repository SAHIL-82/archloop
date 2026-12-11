"""Adapt a sim_trace to cell-spu-sim's viewer formats, plus a compact lane view.

The viewer shows up to 8 SPEs with an even and an odd pipe, so port index p is
presented as SPE p//2, pipe p%2. "SPE n" in the viewer therefore means a port
pair of one core, not a separate core.
"""
import json
from collections import Counter

LANES = {"int": "INT", "lsu": "LSU", "fp_simd": "FP_SIMD"}
# Viewer stall vocabulary; the original cause is kept in `cause`.
SPU_REASON = {"RAW_DEP": "raw_hazard", "PORT_CONTENTION": "pipe_conflict", "LSU_BANDWIDTH": "ls_busy",
              "ROB_FULL": "sync", "PRF_INT_FULL": "sync", "PRF_FP_FULL": "sync", "PRF_FLAGS_FULL": "sync",
              "LSQ_FULL": "sync", "BRANCH_LIMIT": "sync", "LDQ_FULL": "sync", "STQ_FULL": "sync",
              "RS_IXU_FULL": "sync", "RS_VXU_FULL": "sync", "RS_LSU_FULL": "sync", "ISSUE_WIDTH": "pipe_conflict",
              "L1D_MISS_L2": "ls_busy", "L2_MISS_SLC": "ls_busy", "DRAM_MISS": "ls_busy", "L1_DTLB_MISS": "ls_busy",
              "STLF_64B_FAIL": "ls_busy", "PAGE_16K_CROSS": "ls_busy",
              "L1D_CONFLICT_MISS": "ls_busy", "STLF_MERGE_FAIL": "ls_busy"}


def _spes(trace):
    ports = len(trace["header"]["ports"])
    if ports > 16:
        raise ValueError(f"{ports} ports exceed the viewer's 8 SPEs x 2 pipes")
    return (ports + 1) // 2


def to_spu_trace(trace: dict) -> list:
    """Returns the JSONL records (header first) of a spu-trace version 1 file."""
    records = [{"schema": "spu-trace", "version": 1, "profile": "cell", "spes": _spes(trace)}]
    port_of = {e["seq"]: e["pipe"] for e in trace["events"] if e["kind"] == "issue"}
    for e in trace["events"]:
        if e["kind"] not in ("issue", "stage_enter", "stall", "insn_execute"):
            continue
        if e["kind"] == "stall" and e["reason"] == "DISPATCH_WIDTH":
            continue  # a full-width dispatch cycle is not a lost cycle
        port = e.get("pipe", port_of.get(e["seq"], 0))
        record = {"c": e["c"], "spe": port // 2, "comp": e["comp"] if e["comp"] in ("issue", "pipe") else "issue",
                  "kind": e["kind"], "seq": e["seq"], "pc": e["pc"], "insn": "0x0", "flags": 0, "asm": e["insn"]}
        if e["kind"] == "issue":
            record.update(pipe=port % 2, slot=min(e["slot"], 1))
        elif e["kind"] == "stage_enter":
            record.update(pipe=port % 2, stage=e["stage"], latency=e["latency"])
        elif e["kind"] == "stall":
            record.update(reason=SPU_REASON.get(e["reason"], "sync"), pipe=port % 2, detail=0, cause=e["reason"])
        else:
            record.update(opcode=0, next_pc=e["pc"], status="0x0")
        records.append(record)
    return records


def to_spu_jsonl(trace: dict) -> str:
    return "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in to_spu_trace(trace))


def to_spu_report_text(trace: dict) -> str:
    """The `--timing-report` text layout that the viewer's parseReport() reads (one block per port pair)."""
    records = to_spu_trace(trace)[1:]
    total = trace["report"][0]["cycles"]
    out = []
    for spe in range(_spes(trace)):
        mine = [r for r in records if r["spe"] == spe]
        issues = Counter(r["c"] for r in mine if r["kind"] == "issue")
        dual = sum(n >= 2 for n in issues.values())
        retired = sum(r["kind"] == "insn_execute" for r in mine)
        out += [f"SPE {spe}",
                f"  total cycles          {total}",
                f"  retired instructions  {retired}",
                f"  IPC                   {retired / total:.3f}",
                f"  dual-issue rate       {100 * dual / len(issues) if issues else 0:.1f}% of issue cycles",
                "  LS grants lost to DMA 0",
                "  cycle breakdown"]
        rows = [("dual issue", dual), ("single issue", len(issues) - dual), ("no issue", total - len(issues))]
        out += [f"    {name:<40} {count:>5} {100 * count / total:6.1f}%" for name, count in rows]
    return "\n".join(out) + "\n"


def to_lane_view(trace: dict) -> dict:
    """ArchLoop's view: INT / LSU / FP_SIMD macro-lanes with the full per-port detail."""
    from ..profiles.loader import get_profile

    ports = get_profile(trace["header"]["profile"])["ports"]
    cycles = trace["report"][0]["cycles"]
    busy, matrix = Counter(), {}
    issue_latency = {}
    for e in trace["events"]:
        if e["kind"] == "issue":
            busy[e["pipe"]] += 1
            matrix.setdefault(e["c"], []).append(ports[e["pipe"]]["id"])
        elif e["kind"] == "stage_enter":
            issue_latency[e["seq"]] = e["latency"]

    def percent(issues, slots):
        return round(100 * issues / (cycles * slots), 1) if cycles else 0.0

    lanes = {}
    for kind, lane in LANES.items():
        members = [p for p in ports if p["kind"] == kind]
        if members:
            lanes[lane] = {"ports": [p["id"] for p in members],
                           "issues": sum(busy[p["index"]] for p in members),
                           "utilization_pct": percent(sum(busy[p["index"]] for p in members), len(members))}
    return {
        "profile": trace["header"]["profile"], "cycles": cycles, "lanes": lanes,
        # Issue counts: an op that holds a port for 2 cycles still counts once.
        "ports": {p["id"]: {"lane": LANES[p["kind"]], "issues": busy[p["index"]],
                            "utilization_pct": percent(busy[p["index"]], 1)} for p in ports},
        "issue_matrix": [[c, matrix[c]] for c in sorted(matrix)],
    }
