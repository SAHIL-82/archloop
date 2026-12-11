"""Five microkernels timed by our Oryon back end and by `llvm-mca -mcpu=oryon-1`, in cycles per iteration.

Run as `python -m simulators.oryon.scripts.mca_side_by_side`. Differences are expected where
data/sched/overrides.json departs from LLVM, and where llvm-mca has no issue queues or store-data ports.
"""
import re
import subprocess

from simulators.frontend import aarch64_parser as parser
from simulators.frontend import compiler_driver as driver
from simulators.oryon import decode, reu
from simulators.profiles import loader


def _fmla(accumulators: int) -> list:
    """Sum of squares over `accumulators` vectors, loaded as pairs."""
    loads = [f"ldp q{16 + k}, q{17 + k}, [x0, #{16 * k}]" for k in range(0, accumulators, 2)]
    return loads + [f"fmla v{k}.4s, v{16 + k}.4s, v{16 + k}.4s" for k in range(accumulators)]


_MULS = [f"mul x{k}, x20, x21" for k in range(4)]

KERNELS = {
    "add x12": [f"add x{k}, x20, x21" for k in range(12)],
    "fmla 4 acc": _fmla(4),
    "fmla 8 acc": _fmla(8),
    "fmla 16 acc": _fmla(16),
    "ld4/st4 AoS 64B": ["ld4 { v0.4s, v1.4s, v2.4s, v3.4s }, [x0], #64",
                        "st4 { v0.4s, v1.4s, v2.4s, v3.4s }, [x1], #64"],
    # no writeback form: llvm-mca has no entry for STPQpost
    "ldp/stp SoA 64B": ["ldp q0, q1, [x0]", "ldp q2, q3, [x0, #32]", "stp q0, q1, [x1]", "stp q2, q3, [x1, #32]",
                        "add x0, x0, #64", "add x1, x1, #64"],
    "mul x4": _MULS,
    "mul x4 + fcvtzs x2": _MULS + ["fcvtzs w10, s20", "fcvtzs w11, s21"],
    "sdiv x4": [f"sdiv x{k}, x20, x21" for k in range(4)],
    "smulh+asr x4": [line for k in range(4) for line in (f"smulh x{k}, x20, x21", f"asr x{k}, x{k}, #3")],
}


def study(lines: list, profile: dict = None, iterations: int = 64) -> reu.StudyResult:
    profile = profile or loader.get_profile("snapdragon-x-elite")
    instructions = [parser.decode_instruction(line) for line in lines]
    decode.tag(instructions, profile)
    return reu.simulate_loop(instructions, profile, iterations=iterations)


def llvm_mca(lines: list, iterations: int = 200) -> float:
    cmd = [driver.find_llvm_mca(), "-mtriple=aarch64-linux-gnu", "-mcpu=oryon-1", f"-iterations={iterations}"]
    proc = subprocess.run(cmd, input="\n".join(lines) + "\n", capture_output=True, text=True, timeout=60)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip())
    return int(re.search(r"Total Cycles:\s+(\d+)", proc.stdout)[1]) / iterations


def main() -> None:
    print(reu.LABEL)
    print(f"{'kernel':<22}{'ours':>8}{'llvm-mca':>10}")
    for name, lines in KERNELS.items():
        mca = f"{llvm_mca(lines):.2f}" if driver.find_llvm_mca() else "n/a"
        print(f"{name:<22}{study(lines).sim.cycles_per_iter:>8.2f}{mca:>10}")


if __name__ == "__main__":
    main()
