"""Clang remark capture/parsing, Mode 1 native builds, Mode 2 static cross-target checks."""
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

from .paths import BUILD, DATASETS, ENGINE, INCLUDE, ROOT

TIMEOUT_S = 15
REMARK_FLAGS = ["-Rpass=loop-vectorize", "-Rpass-missed=loop-vectorize", "-Rpass-analysis=loop-vectorize"]
_REMARK_RE = re.compile(r"^(?P<file>[^\s:][^:]*):(?P<line>\d+):(?P<col>\d+): remark: (?P<msg>.*?) \[-Rpass(?P<k>-missed|-analysis)?=loop-vectorize\]\s*$")

# Translation unit that forces emission of every kernel under test.
TU_SOURCES = {
    "baseline": ('#include "baseline_kernel.hpp"\n'
                 "AggregateResult w_base(const TelemetryRecord* r, std::size_t n, std::int32_t t){return baseline_kernel(r,n,t);}\n"),
    "candidate": ('#include "candidate_kernel.hpp"\n'
                  "AggregateResult w_soa(const SoAData& s, std::size_t n, std::int32_t t){return run_candidate_soa(s,n,t);}\n"
                  "AggregateResult w_one(const TelemetryRecord* r, std::size_t n, std::int32_t t){return run_candidate_oneshot(r,n,t);}\n"),
    "negative_control": ('#include "negative_control.hpp"\n'
                         "float w_neg(const float* i, float* o, std::size_t n, float a){return negative_control(i,o,n,a);}\n"),
}


def parse_remarks(text: str) -> list[dict]:
    out = []
    for ln in text.splitlines():
        m = _REMARK_RE.match(ln.strip())
        if not m:
            continue
        kind = {None: "vectorized", "-missed": "missed", "-analysis": "analysis"}[m["k"]]
        out.append({"file": os.path.basename(m["file"]), "line": int(m["line"]), "kind": kind, "message": m["msg"]})
    return out


def _run(cmd, cwd=None, timeout=TIMEOUT_S, env=None):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=cwd, env=env)
        return p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired:
        return 124, "", f"timeout after {timeout}s: {' '.join(cmd[:3])}..."


def check_remarks(kernel: str, flags: list[str], emit_asm: bool = False, include_dir: Path = INCLUDE) -> dict:
    """Compile one kernel TU with vectorizer remarks. Never produces timings."""
    if kernel not in TU_SOURCES:
        raise ValueError(f"unknown kernel '{kernel}'")
    with tempfile.TemporaryDirectory(prefix="archloop_") as td:
        src = Path(td) / "tu.cpp"
        src.write_text(TU_SOURCES[kernel])
        out = Path(td) / ("out.s" if emit_asm else "out.o")
        cmd = ["clang++", "-std=c++17", *flags, f"-I{include_dir}"]
        if not emit_asm:
            cmd.append("-c")
        cmd += [str(src), "-o", str(out), *REMARK_FLAGS]
        rc, _, err = _run(cmd)
        remarks = parse_remarks(err)
        errors = "\n".join(l for l in err.splitlines() if "error" in l or "timeout" in l)[:4000]
        return {
            "kernel": kernel, "ok": rc == 0, "flags": flags, "remarks": remarks,
            "vectorized": any(r["kind"] == "vectorized" for r in remarks),
            "compile_errors": errors if rc != 0 else "",
            "output": "assembly (temp, discarded)" if emit_asm else "object (discarded)",
        }


def _remove_outputs(targets):
    """Delete these targets' objects and binaries so they always recompile: make 3.81 (macOS) compares
    mtimes at 1s resolution and would keep a stale binary after a quick rewrite of candidate_kernel.hpp."""
    for t in targets:
        for obj in (BUILD / "CMakeFiles" / f"{t}.dir").rglob("*.o"):
            obj.unlink(missing_ok=True)
        (BUILD / t).unlink(missing_ok=True)


def native_build(targets=("verifier", "bench_runner", "executor")) -> dict:
    """Mode 1: (re)configure + build engine in Release via CMake."""
    rc, out, err = _run(["cmake", "-S", str(ENGINE), "-B", str(BUILD), "-DCMAKE_BUILD_TYPE=Release"], timeout=300)
    if rc == 0:
        _remove_outputs(targets)
        rc, out2, err2 = _run(["cmake", "--build", str(BUILD), "--target", *targets, "-j"], timeout=600)
        out, err = out + out2, err + err2
    errs = "\n".join(l for l in (out + err).splitlines() if "error" in l.lower() or "Error" in l)[:4000]
    return {"ok": rc == 0, "errors": errs if rc else "", "log_tail": (out + err)[-1500:]}


def run_verifier(dataset: Path | None = None) -> dict:
    env = {**os.environ, "ARCHLOOP_DATASET": str(dataset or DATASETS / "telemetry_1m.bin")}
    rc, out, err = _run([str(BUILD / "verifier")], cwd=ROOT, timeout=120, env=env)
    try:
        report = json.loads(out)
    except Exception:
        report = None
    return {"ok": rc == 0, "report": report, "stderr": err[-2000:], "stdout": out[-2000:] if report is None else ""}


def ensure_dataset(name: str) -> Path:
    sizes = {"telemetry_1m": 1_000_000, "telemetry_3m": 3_000_000, "telemetry_5m": 5_000_000}
    if name not in sizes:
        raise ValueError(f"unknown dataset '{name}'")
    path = DATASETS / f"{name}.bin"
    if not path.exists():
        DATASETS.mkdir(exist_ok=True)
        if not (BUILD / "dataset_gen").exists():
            b = native_build(("dataset_gen",))
            if not b["ok"]:
                raise RuntimeError("dataset_gen build failed: " + b["errors"])
        rc, _, err = _run([str(BUILD / "dataset_gen"), str(path), str(sizes[name]), "42"], cwd=ROOT, timeout=120)
        if rc != 0:
            raise RuntimeError("dataset_gen failed: " + err)
    return path


def run_bench(dataset: Path, repetitions: int = 5) -> dict:
    """Google Benchmark medians (ms) for AoS baseline / one-shot / kernel-only."""
    env = {**os.environ, "ARCHLOOP_DATASET": str(dataset)}
    try:
        p = subprocess.run([str(BUILD / "bench_runner"), f"--benchmark_repetitions={repetitions}",
                            "--benchmark_report_aggregates_only=true", "--benchmark_format=json"],
                           capture_output=True, text=True, timeout=300, cwd=ROOT, env=env)
        data = json.loads(p.stdout)
    except Exception as e:
        return {"ok": False, "error": str(e)}
    med = {}
    for b in data.get("benchmarks", []):
        if b.get("aggregate_name") == "median":
            med[b["run_name"]] = round(b["real_time"], 4)
    base = med.get("BM_Baseline_AoS")
    res = {"ok": bool(med), "median_ms": med, "speedup": {}}
    if base:
        for k in ("BM_Candidate_OneShot", "BM_Candidate_KernelOnly"):
            if k in med and med[k] > 0:
                res["speedup"][k] = round(base / med[k], 2)
    return res


def run_executor(mode: str, dataset: Path, threshold: int) -> dict:
    rc, out, err = _run([str(BUILD / "executor"), mode, str(dataset), str(threshold)], cwd=ROOT, timeout=120)
    if rc != 0:
        return {"ok": False, "error": err.strip()}
    return {"ok": True, **json.loads(out)}
