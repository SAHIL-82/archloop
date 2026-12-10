"""Measure the calibration kernels on this Mac and compare them with the simulator.

    sudo python3 -m simulators.calibration.run_calibration                    # PMU counters
    python3 -m simulators.calibration.run_calibration --mode=wallclock       # no root needed

This compiles and RUNS the kernels in kernels.py on the host. It runs no other code.
Without root, --mode=kpc falls back to wall-clock timing.
"""
import argparse
import datetime
import json
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

from ..engine import compare
from ..frontend import compiler_driver
from ..profiles.loader import get_profile
from . import metrics, report
from .kernels import KERNELS, get_kernel

HERE = Path(__file__).resolve().parent
EVENTS = ("FIXED_CYCLES", "FIXED_INSTRUCTIONS", "L1D_CACHE_MISS_LD_NONSPEC", "BRANCH_COND_MISPRED_NONSPEC",
          "MAP_STALL_DISPATCH", "MAP_DISPATCH_BUBBLE", "RETIRE_UOP")
THROTTLE_FRACTION = 0.85

M1, M3, M4 = "apple_m1_firestorm", "apple_m3_everest", "apple_m4_everest"
CPU_FAMILIES = {  # hw.cpufamily, used when the brand string is not recognised
    0x1B588BB3: "M1", 0xDA33D83D: "M2",
    0xFA33415E: "M3", 0x5F4DEA93: "M3", 0x72015832: "M3",
    0x6F5129AC: "M4", 0x17D5B93A: "M4",
}
GENERATIONS = {"M1": (M1, None), "M3": (M3, None), "M4": (M4, None),
               "M2": (M1, "M2 has no profile; using M1 Firestorm, the closest decode width and timings")}


class CalibrationError(RuntimeError):
    pass


def _sysctl(name: str) -> str:
    proc = subprocess.run(["/usr/sbin/sysctl", "-n", name], capture_output=True, text=True)
    return proc.stdout.strip() if proc.returncode == 0 else ""


def detect_host(brand: str = None, family: int = None) -> dict:
    """Map this Mac (or the given brand/family) to a profile, with notes on any approximation."""
    if brand is None:
        brand = _sysctl("machdep.cpu.brand_string")
    if family is None:
        family = int(_sysctl("hw.cpufamily") or 0)
    family &= 0xFFFFFFFF
    words = brand.split()
    generation = words[1] if words[:1] == ["Apple"] and len(words) > 1 else None
    if generation is None or not generation[1:].isdigit():
        generation = CPU_FAMILIES.get(family)
    notes = []
    if generation in GENERATIONS:
        profile, note = GENERATIONS[generation]
        notes += [note] if note else []
    else:
        profile = M4
        notes.append(f"no profile for {brand or hex(family)}; using M4 Everest as the nearest")
    if any(word in ("Pro", "Max", "Ultra") for word in words):
        notes.append(f"{brand} has more memory bandwidth and L2 than the base-chip profile assumes")
    return {"brand": brand, "cpufamily": f"0x{family:08x}", "profile": profile, "notes": notes}


def require_apple_silicon():
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise CalibrationError("calibration runs only on an Apple Silicon Mac")
    if not compiler_driver.find_clang():
        raise CalibrationError("clang++ not found (set CLANGXX)")


def _run(command, cwd, timeout):
    try:
        proc = subprocess.run(command, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise CalibrationError(f"{command[0]} timed out after {timeout}s") from exc
    if proc.returncode:
        raise CalibrationError(f"{Path(command[0]).name} failed ({proc.returncode}): {proc.stderr.strip()[-2000:]}")
    return proc.stdout


class Harness:
    """Builds kernels against kpc_harness.c in a private temporary directory."""

    def __init__(self, profile: dict, workdir):
        require_apple_silicon()
        self.workdir = Path(workdir)
        self.clangxx = compiler_driver.find_clang()
        self.flags = [*(f for f in compiler_driver.BASE_FLAGS if f != "-S"),
                      f"-mcpu={profile['isa']['mcpu']}", "-target", profile["isa"]["target_triple"]]
        self.object = self.workdir / "kpc_harness.o"
        _run(["/usr/bin/clang", "-O2", "-Wall", "-Wextra", "-Werror", "-c", str(HERE / "kpc_harness.c"),
              "-o", str(self.object)], self.workdir, 60)

    def build(self, kernel) -> Path:
        # The kernel is its own translation unit, compiled with the flags the model analyses.
        source = self.workdir / f"{kernel.name}_kernel.cpp"
        driver = self.workdir / f"{kernel.name}_driver.cpp"
        source.write_text(kernel.source)
        driver.write_text(kernel.driver())
        binary = self.workdir / kernel.name
        objects = []
        for unit in (source, driver):
            objects.append(unit.with_suffix(".o"))
            _run([self.clangxx, *self.flags, "-I", str(HERE), "-c", str(unit), "-o", str(objects[-1])],
                 self.workdir, 60)
        _run([self.clangxx, *self.flags, *map(str, objects), str(self.object), "-o", str(binary)],
             self.workdir, 60)
        return binary

    def measure(self, binary: Path, mode: str = "wallclock", trials: int = 9, reps: int = 0) -> dict:
        out = _run([str(binary), f"--mode={mode}", f"--trials={trials}", f"--reps={reps}",
                    f"--events={','.join(EVENTS)}"], self.workdir, 300)
        return json.loads(out)

    def database_name(self, binary: Path) -> str:
        return json.loads(_run([str(binary), "--info"], self.workdir, 30))["kpep_db"]


def predict(kernel, profile_name: str) -> dict:
    if kernel.trace_driver:
        return compare.predict(kernel.source, profile_name, work=kernel.work_per_iter,
                               address_source="native", driver=kernel.trace_driver)
    return compare.predict(kernel.source, profile_name, work=kernel.work_per_iter,
                           working_set_bytes=kernel.working_set_bytes)


def make_row(kernel, predicted: dict, measured: dict, peak_ghz: float) -> dict:
    cpe, ghz = measured["cycles_per_element"], measured["effective_ghz"]
    return {
        "name": kernel.name, "group": kernel.group, "pair": list(kernel.pair) if kernel.pair else None,
        "predicted": predicted["cycles_per_element"],
        "simulated": predicted["sim_cycles_per_element"],
        "cyclone": predicted["cyclone_cycles_per_element"],
        "measured": cpe,
        "error_pct": metrics.error_pct(predicted["cycles_per_element"], cpe),
        "measured_gflops": kernel.flops_per_element / cpe * ghz,
        "predicted_gflops": kernel.flops_per_element / predicted["cycles_per_element"] * peak_ghz,
        "binding": predicted["binding"],
        "effective_ghz": ghz,
        "throttle_suspect": ghz < THROTTLE_FRACTION * peak_ghz,
        "spread_pct": measured["spread_pct"],
        "events_per_element": measured["events_per_element"],
    }


def calibrate(kernels=KERNELS, mode: str = "kpc", trials: int = 9, log=lambda line: None) -> dict:
    require_apple_silicon()
    host = detect_host()
    profile = get_profile(host["profile"])
    peak = profile["clock"]["peak_ghz"]
    rows, modes, reasons, skipped = [], set(), set(), set()
    with tempfile.TemporaryDirectory(prefix="archloop-calib-") as tmp:
        harness = Harness(profile, tmp)
        for kernel in kernels:
            log(f"{kernel.name}: predicting, then measuring")
            predicted = predict(kernel, profile["id"])
            binary = harness.build(kernel)
            measured = harness.measure(binary, mode, trials)
            host.setdefault("kpep_db", harness.database_name(binary))
            modes.add(measured["mode"])
            reasons.update(filter(None, [measured["fallback_reason"]]))
            skipped.update(measured["skipped_events"])
            rows.append(make_row(kernel, predicted, measured, peak))
    return {
        "generated": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "profile": profile["id"], "host": host,
        "mode": "+".join(sorted(modes)), "fallback_reasons": sorted(reasons), "skipped_events": sorted(skipped),
        "peak_ghz": peak,
        "metrics": metrics.summarize(rows),
        "kernels": rows,
    }


def repredict(previous: dict) -> dict:
    """Re-run only the model against measurements already in a report. Executes nothing new
    except the sandboxed address tracer, and needs no root."""
    require_apple_silicon()
    profile = get_profile(previous["profile"])
    peak = previous["peak_ghz"]
    rows = []
    for old in previous["kernels"]:
        measured = {"cycles_per_element": old["measured"], "effective_ghz": old["effective_ghz"],
                    "spread_pct": old["spread_pct"], "events_per_element": old["events_per_element"]}
        kernel = get_kernel(old["name"])
        rows.append(make_row(kernel, predict(kernel, profile["id"]), measured, peak))
    return {**previous, "repredicted": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "metrics": metrics.summarize(rows), "kernels": rows}


def markdown(result: dict) -> str:
    def number(value, spec=".3f"):
        return "-" if value is None else format(value, spec)

    m = result["metrics"]
    lines = [f"## Calibration: {result['host']['brand']} -> {result['profile']} ({result['mode']})"]
    lines += [f"> {note}" for note in result["host"]["notes"]]
    lines += [f"> wall-clock fallback: {reason}" for reason in result["fallback_reasons"]]
    if result["skipped_events"]:
        lines.append(f"> events not counted: {', '.join(result['skipped_events'])}")
    if any(r["throttle_suspect"] for r in result["kernels"]):
        lines.append("> WARNING: some runs were below 85% of peak clock (throttling or an E-core)")
    lines += ["", "Cycles per element.", "",
              "| kernel | predicted | simulator | measured | error | GFLOP/s | GHz | bound |",
              "|---|---|---|---|---|---|---|---|"]
    for r in result["kernels"]:
        lines.append(f"| {r['name']} | {number(r['predicted'])} | {number(r['simulated'])} | "
                     f"{number(r['measured'])} | {r['error_pct']:+.0f}% | "
                     f"{number(r['measured_gflops'] or None, '.1f')} | {r['effective_ghz']:.2f} | {r['binding']} |")
    lines += ["",
              f"- MAPE, L1 compute: **{number(m['mape_l1_compute_pct'], '.1f')}%** "
              f"(simulator {number(m['sim_mape_l1_compute_pct'], '.1f')}%, "
              f"stock Cyclone {number(m['cyclone_mape_l1_compute_pct'], '.1f')}%)",
              f"- MAPE, all {m['kernels']} kernels: **{number(m['mape_all_pct'], '.1f')}%**",
              f"- Kendall tau: **{number(m['kendall_tau'], '.2f')}**",
              f"- Direction right: **{m['directional_correct']}/{m['directional_pairs']}** pairs"]
    for key, pair in m["pairs"].items():
        lines.append(f"  - {key}: predicted {pair['predicted_speedup']:.2f}x, measured "
                     f"{pair['measured_speedup']:.2f}x{'' if pair['agrees'] else ' (WRONG)'}")
    if m["l2_bandwidth"]:
        lines.append(f"- L2: {m['l2_bandwidth']['advice']}")
    return "\n".join(lines)


def write_report(result: dict, path: Path):
    path = Path(path)
    path.write_text(json.dumps(result, indent=2) + "\n")
    if os.geteuid() == 0 and os.environ.get("SUDO_UID"):  # hand the file back to the user
        os.chown(path, int(os.environ["SUDO_UID"]), int(os.environ.get("SUDO_GID", -1)))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=("kpc", "wallclock"), default="kpc")
    parser.add_argument("--kernels", help="comma-separated subset (not saved unless --out is given)")
    parser.add_argument("--trials", type=int, default=9)
    parser.add_argument("--out", type=Path, help=f"report path (default {report.report_path()})")
    parser.add_argument("--repredict", action="store_true",
                        help="re-score the saved report's measurements with the current model")
    args = parser.parse_args(argv)
    if args.repredict:
        path = args.out or report.report_path()
        try:
            result = repredict(json.loads(report.report_path().read_text()))
        except (OSError, ValueError, KeyError, CalibrationError) as exc:
            print(f"error: cannot re-score {report.report_path()}: {exc}", file=sys.stderr)
            return 1
        print(markdown(result))
        write_report(result, path)
        print(f"\nwrote {path}")
        return 0
    try:
        kernels = [get_kernel(n) for n in args.kernels.split(",")] if args.kernels else KERNELS
        result = calibrate(kernels, args.mode, args.trials,
                           log=lambda line: print(line, file=sys.stderr, flush=True))
    except (CalibrationError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(markdown(result))
    path = args.out or (None if args.kernels else report.report_path())
    if path:
        write_report(result, path)
        print(f"\nwrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
