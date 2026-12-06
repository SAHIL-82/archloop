"""Static evidence from emitted assembly text (.s). Pure text parsing; llvm-mca (if installed) only reads instructions,
nothing is ever assembled into a runnable binary or executed."""
import os
import re
import shutil
import tempfile
from pathlib import Path

from . import clang_runner as cr

MCA_CANDIDATES = ["/opt/homebrew/opt/llvm/bin/llvm-mca", "/usr/local/opt/llvm/bin/llvm-mca"]
# target_id -> (triple, cpu). Targets not listed are skipped (mca omitted, never an error).
MCA_TARGETS = {
    "apple_silicon": ("arm64-apple-darwin", "apple-m1"),
    "intel_x86": ("x86_64-apple-darwin", "haswell"),
    "mobile_arm64": ("aarch64-linux-gnu", "cortex-a78"),
}

_LABEL = re.compile(r"^\s*([\w.$@]+):")
_COND_BRANCH = re.compile(r"^(b\.\w+|cbn?z|tbn?z|j(?!mp\b)\w+)$")
_ANY_BRANCH = re.compile(r"^(b|b\.\w+|cbn?z|tbn?z|j\w+)$")
_VEC_MNEMONIC = re.compile(r"\.\d*[bhsdq]$")          # Apple syntax: add.2d, ld2.2s, and.16b
_VEC_OPERAND = re.compile(r"\bv\d+\.\d*[bhsdq]\b|\b[xyz]mm\d+\b|\bq\d+\b")  # v0.4s / xmm0 / ymm1 / q0


def _clean(line: str) -> str:
    # ';' (Darwin/ARM) and '//' start comments; '#' only when followed by whitespace (ARM immediates look like '#0x7').
    return re.split(r";|//|(?<!\S)#+(?=\s|$)", line, maxsplit=1)[0].strip()


def _parse(asm: str):
    """-> list of ('label', name, raw) | ('ins', mnemonic, operands, raw) for the text section (directives dropped)."""
    items = []
    for raw in asm.splitlines():
        if re.match(r"\s*(;|#|//)\s*%bb\.\d+:", raw):
            items.append(("label", "%bb", raw))  # unlabeled basic block marker (may carry 'in Loop: Header=' info)
            continue
        code = _clean(raw)
        if not code:
            continue
        m = _LABEL.match(code)
        if m:
            items.append(("label", m.group(1), raw))
            code = code[m.end():].strip()
            if not code:
                continue
        if code.startswith("."):
            continue
        parts = code.split(None, 1)
        mn, ops = parts[0].lower(), (parts[1].strip() if len(parts) > 1 else "")
        items.append(("ins", mn, ops, raw))
    return items


def _is_simd(mn: str, ops: str) -> bool:
    if _ANY_BRANCH.match(mn) or mn in ("ret", "jmp"):
        return False
    return bool(_VEC_MNEMONIC.search(mn) or _VEC_OPERAND.search(ops.lower()))


def _counts(ins):
    return {"instructions": len(ins),
            "conditional_branches": sum(1 for i in ins if _COND_BRANCH.match(i[1])),
            "simd_ops": sum(1 for i in ins if _is_simd(i[1], i[2]))}


def _bb_id(name: str) -> str:
    return name.lstrip(".").lstrip("L")  # LBB0_7 / .LBB0_7 -> BB0_7


def find_hot_loop(items):
    """Largest Clang-annotated loop: header label ('Loop Header' comment) plus blocks tagged 'Header=<id>', extended to the
    back-edge branch. Returns (start, end) item indexes or None."""
    best = None
    for i, it in enumerate(items):
        if it[0] != "label" or "Loop Header" not in it[2]:
            continue
        hid = _bb_id(it[1])
        start, end = i, i
        for j, x in enumerate(items):
            if x[0] == "label" and re.search(rf"Header={re.escape(hid)}\b", x[2]):
                start = min(start, j)
                k = j + 1
                while k < len(items) and items[k][0] != "label":
                    k += 1
                end = max(end, k - 1)
        for j in range(len(items) - 1, i, -1):
            x = items[j]
            if x[0] == "ins" and _ANY_BRANCH.match(x[1]) and x[2].split(",")[-1].strip() == it[1]:
                end = max(end, j)
                break
        if end == i:  # no back-edge found: fall back to the header's own block
            k = i + 1
            while k < len(items) and items[k][0] != "label":
                k += 1
            end = k - 1
        n = sum(1 for x in items[start:end + 1] if x[0] == "ins")
        if best is None or n > best[2]:
            best = (start, end, n)
    return (best[0], best[1]) if best else None


def elements_per_iteration(remarks: list[dict]) -> int:
    """Vectorization width x interleave count from Clang's remark (1 = scalar; Clang may still unroll scalar loops)."""
    best = 1
    for r in remarks:
        if r.get("kind") == "vectorized":
            w = re.search(r"vectorization width: (\d+)", r["message"])
            c = re.search(r"interleaved count: (\d+)", r["message"])
            if w:
                best = max(best, int(w.group(1)) * (int(c.group(1)) if c else 1))
    return best


def loop_text(asm: str) -> str:
    """Hot-loop instructions (+ internal labels) with comments/directives removed, suitable for llvm-mca."""
    items = _parse(asm)
    span = find_hot_loop(items)
    if not span:
        return ""
    out = []
    for x in items[span[0]:span[1] + 1]:
        if x[0] == "label":
            if x[1] != "%bb":
                out.append(f"{x[1]}:")
        else:
            out.append(f"{x[1]} {x[2]}".strip())
    defined = {l[:-1] for l in out if l.endswith(":")}
    for x in items[span[0]:span[1] + 1]:  # branches leaving the loop: define their targets at the end so the snippet assembles
        if x[0] == "ins" and _ANY_BRANCH.match(x[1]):
            t = x[2].split(",")[-1].strip()
            if re.fullmatch(r"[\w.$@]+", t) and t not in defined:
                defined.add(t)
                out.append(f"{t}:")
    return "\n".join(out) + "\n"


def find_mca() -> str | None:
    return shutil.which("llvm-mca") or next((p for p in MCA_CANDIDATES if os.access(p, os.X_OK)), None)


def run_mca(loop: str, target_id: str, mca_path: str | None = None) -> dict | None:
    """Simulated cycles for the hot loop, or None if llvm-mca is missing/unsupported/fails. Never raises."""
    mca = mca_path if mca_path is not None else find_mca()  # "" disables
    if not mca or not loop or target_id not in MCA_TARGETS:
        return None
    triple, cpu = MCA_TARGETS[target_id]
    try:
        with tempfile.TemporaryDirectory(prefix="archloop_mca_") as td:
            src = Path(td) / "loop.s"
            src.write_text(loop)
            rc, out, _ = cr._run([mca, f"-mtriple={triple}", f"-mcpu={cpu}", "--iterations=100", str(src)], cwd=td, timeout=cr.TIMEOUT_S)
    except Exception:
        return None
    if rc != 0:
        return None
    g = lambda k: re.search(rf"^{k}:\s+([\d.]+)", out, re.M)
    cyc, ipc, rt = g("Total Cycles"), g("IPC"), g("Block RThroughput")
    if not (cyc and ipc and rt):
        return None
    return {"total_cycles": float(cyc.group(1)), "ipc": float(ipc.group(1)), "block_rthroughput": float(rt.group(1)),
            "iterations": 100, "cpu": cpu}


def compute(asm: str, remarks: list[dict], target_id: str, mca_path: str | None = None) -> dict:
    items = _parse(asm)
    ins = [x for x in items if x[0] == "ins"]
    span = find_hot_loop(items)
    hot = [x for x in items[span[0]:span[1] + 1] if x[0] == "ins"] if span else []
    return {"elements_per_iteration": elements_per_iteration(remarks), "function": _counts(ins),
            "hot_loop": _counts(hot) if span else None, "mca": run_mca(loop_text(asm), target_id, mca_path)}
