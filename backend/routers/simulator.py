"""Silicon simulator endpoints under /api/simulator.

Static prediction only: submitted code is compiled to assembly and analysed, never run.
"""
import re
import sys
import threading

from fastapi import APIRouter
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from services import custom_cpp, safety
from services.paths import INCLUDE, ROOT

if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))  # for the `simulators` package

from simulators.calibration import report as calibration_report  # noqa: E402
from simulators.engine import compare as sim  # noqa: E402
from simulators.engine.trace_gen import TraceUnknown  # noqa: E402
from simulators.frontend.compiler_driver import CompileError  # noqa: E402
from simulators.oryon import regimes as oryon_regimes, runner as oryon_sim  # noqa: E402
from simulators.profiles.loader import get_profile, list_profiles  # noqa: E402
from simulators.x86 import runner as x86_sim  # noqa: E402

router = APIRouter(prefix="/api/simulator", tags=["simulator"])

MAX_HEADER_BYTES = 64 * 1024
WORKING_SET_RANGE = (1 << 10, 256 << 20)
KERNEL_HEADERS = custom_cpp.ALLOWED_HEADERS | {"climits"}
ENTRY_POINTS = ("run_candidate_soa", "baseline_kernel", "negative_control")
TYPES_INCLUDE = '#include "telemetry_types.hpp"'

X86_LABEL = "Intel / AMD x86-64"
FAMILY_LABELS = {"apple_silicon": "Apple Silicon", "intel_x86": X86_LABEL, "amd_x86": X86_LABEL,
                 "snapdragon": "Snapdragon X Elite", "arm_mobile": "Mobile ARM"}
FAMILY_ORDER = ("Apple Silicon", X86_LABEL, "Snapdragon X Elite")
PLANNED = ("Mobile ARM",)
X86_BADGE = "Model Estimate — Uncalibrated"
X86_PROVENANCE = "Model estimate — uncalibrated (public specifications and uops.info tables)"
ORYON_BADGE = "Model Estimate — Unvalidated"
ORYON_PROVENANCE = "Model estimate — unvalidated (public specifications, LLVM schedule and tagged estimates)"
ORYON_LAYOUTS = ("staggered", "aligned_16k")

_busy = threading.Lock()  # one simulation at a time: they are CPU bound


class OryonOptions(BaseModel):
    """Snapdragon only; any non-default value with another processor is rejected."""
    clock_mode: str | None = None  # otherwise taken from `mode`
    abi: str = "classic_arm64"
    large_pages: bool = False
    layout: str = "staggered"


class RunReq(OryonOptions):
    profile_id: str
    cpp_code: str
    working_set_bytes: int | None = None
    mode: str = "peak"
    work_per_iter: int | None = None


class CompareReq(OryonOptions):
    profile_id: str
    original_cpp: str
    optimized_cpp: str
    working_set_bytes: int | None = None
    mode: str = "peak"
    work_per_iter: list[int] | None = None
    include_trace: bool = False  # adds the archloop-sim-trace document of the optimized kernel


class Rejected(ValueError):
    pass


def _error(status: int, message: str):
    return JSONResponse(status_code=status, content={"error": message[:4000]})


# ---- screening -------------------------------------------------------------

def _normalize(code: str) -> str:
    """The text the preprocessor will really see: lines spliced, comments blanked.

    Everything below screens this text, and this exact text is what gets compiled, so a
    directive cannot hide behind a comment, a line splice or an unusual spelling.
    """
    code = code.replace("\r\n", "\n").replace("\r", "\n")
    code = re.sub(r"\\[ \t\f\v]*\n", "", code)
    if 'R"' in code or "%:" in code or "??" in code:
        raise Rejected("blocked construct (raw string, digraph or trigraph)")
    code = safety._TOKEN.sub(lambda m: " " if m["comment"] else m[0], code)
    if not all(c in "\n\t" or " " <= c <= "~" for c in code):
        raise Rejected("code outside comments must be plain ASCII")
    return code


def _check_kernel_header(code: str):
    """ArchLoop's own kernel headers: the Agnes blocklist plus a strict directive list."""
    bad = safety.check_kernel(code)
    if bad:
        raise Rejected(bad)
    for line in code.split("\n"):
        directive = re.match(r"\s*#\s*(\w*)\s*(.*?)\s*$", line)
        if not directive:
            continue
        name, rest = directive.groups()
        if name == "include":
            system = re.fullmatch(r"<([\w./]+)>", rest)
            if rest != '"telemetry_types.hpp"' and not (system and system[1] in KERNEL_HEADERS):
                raise Rejected(f"blocked #include {rest}")
        elif name == "pragma":
            if rest != "once" and not rest.startswith("clang loop"):
                raise Rejected(f"blocked #pragma {rest}")
        elif name not in ("define", "ifdef", "ifndef", "if", "else", "elif", "endif", "undef", ""):
            raise Rejected(f"unsupported preprocessor directive #{name}")


def prepare(code: str):
    """Screen submitted code and return (compilable source, entry function or None)."""
    if not code.strip():
        raise Rejected("code must be a non-empty string")
    if len(code.encode("utf-8", "replace")) > MAX_HEADER_BYTES:
        raise Rejected(f"code exceeds {MAX_HEADER_BYTES} bytes")
    code = _normalize(code)
    if not any(line.strip() == TYPES_INCLUDE for line in code.split("\n")):
        bad = custom_cpp.validate(code)  # the same rules as /api/custom_cpp
        if bad:
            raise Rejected(bad)
        return code, None

    _check_kernel_header(code)
    types = (INCLUDE / "telemetry_types.hpp").read_text().replace("#pragma once", "")
    code = re.sub(r"^\s*#\s*pragma\s+once\s*$", "", code, flags=re.M)
    code = code.replace(TYPES_INCLUDE, types, 1)
    # Header functions are `inline`, so only referenced ones are emitted. Un-inline just the
    # kernel the harness times; the others (such as the SoA conversion) stay out of the way.
    for entry in ENTRY_POINTS:
        pattern = rf"\b(?:static\s+)?inline\s+(?=[^;{{}}]*?\b{entry}\s*\()"
        if re.search(pattern, code):
            return re.sub(pattern, "", code), entry
    raise Rejected(f"kernel header has none of the entry points {', '.join(ENTRY_POINTS)}")


# ---- helpers -----------------------------------------------------------------

def _selectable_profile(profile_id: str) -> dict:
    try:
        profile = get_profile(profile_id)
    except (KeyError, ValueError) as exc:
        raise Rejected(f"unknown profile {profile_id!r}") from exc
    if profile["family"] == "llvm_reference":
        raise Rejected(f"{profile['id']} is a reference baseline, not a selectable processor")
    if profile.get("lifecycle") == "stub":
        raise Rejected(f"{profile['id']} is not modelled yet")
    return profile


def _is_x86(profile: dict) -> bool:
    return profile["isa"]["arch"] == "x86_64"


def _is_oryon(profile: dict) -> bool:
    return profile["family"] == "snapdragon"


def _engine(profile: dict):
    """The module whose `simulate_kernel` and `compare` model this processor."""
    if _is_oryon(profile):
        return oryon_sim
    return x86_sim if _is_x86(profile) else sim


def _oryon_arguments(req: OryonOptions, profile: dict, mode: str) -> dict:
    """The clock and, for Snapdragon, the regime arguments of the engine call."""
    if not _is_oryon(profile):
        defaults = OryonOptions()
        extra = [name for name in OryonOptions.model_fields if getattr(req, name) != getattr(defaults, name)]
        if extra:
            raise Rejected(f"{', '.join(extra)}: only Snapdragon X Elite takes these settings")
        return {"clock_mode": mode}
    for name, value, allowed in (("clock_mode", req.clock_mode, (None, *oryon_regimes.CLOCK_MODES)),
                                 ("abi", req.abi, oryon_regimes.ABIS), ("layout", req.layout, ORYON_LAYOUTS)):
        if value not in allowed:
            raise Rejected(f"{name} must be one of {', '.join(filter(None, allowed))}")
    return {"clock_mode": req.clock_mode or mode, "abi": req.abi, "large_pages": req.large_pages,
            "layout": req.layout}


def _provenance(profile: dict, calibration) -> str:
    if _is_x86(profile):
        return X86_PROVENANCE
    if _is_oryon(profile):
        return ORYON_PROVENANCE
    if calibration:
        return f"Measured on {calibration['host']}"
    return "No hardware measurements exist for this processor"


def _check_request(profile_id, working_set_bytes, mode, work) -> dict:
    profile = _selectable_profile(profile_id)
    if mode not in ("peak", "sustained"):
        raise Rejected("mode must be 'peak' or 'sustained'")
    low, high = WORKING_SET_RANGE
    if working_set_bytes is not None and not low <= working_set_bytes <= high:
        raise Rejected(f"working_set_bytes must be between {low} and {high}")
    if work is not None and not all(0 < w <= 4096 for w in work):
        raise Rejected("work_per_iter must be between 1 and 4096")
    return profile


def _guarded(action):
    """Run a simulation, mapping refusals to 400 (bad request) or 422 (cannot be modelled)."""
    if not _busy.acquire(timeout=30):
        return _error(409, "the simulator is busy; try again")
    try:
        return action()
    except Rejected as exc:
        return _error(400, str(exc))
    except CompileError as exc:
        return _error(422, f"compile failed: {exc}")
    except (TraceUnknown, sim.WorkUnknown, ValueError) as exc:
        return _error(422, f"cannot model this kernel: {exc}")
    finally:
        _busy.release()


# ---- endpoints -------------------------------------------------------------

@router.get("/profiles")
def profiles():
    families = {}
    for profile_id in list_profiles():
        p = get_profile(profile_id)
        reference = p["family"] == "llvm_reference"
        label = "Reference" if reference else FAMILY_LABELS.get(p["family"], p["family"].replace("_", " ").title())
        calibration = calibration_report.summary_for(p["id"])
        factor = p["clock"].get("sustained_thermal_factor")
        families.setdefault(label, []).append({
            "id": p["id"], "vendor": p["vendor"], "core": p["core_name"], "isa": p["isa"]["arch"],
            "peak_ghz": p["clock"]["peak_ghz"],
            "sustained_ghz": round(p["clock"]["peak_ghz"] * factor, 3) if factor else None,
            "reference": reference,
            "calibration_status": "measured" if calibration else p["calibration_status"],
            "calibration": calibration,
            "arch_group": "reference" if reference else "x86_64" if _is_x86(p) else p["family"],
            "provenance": _provenance(p, calibration),
        })
    rank = {name: position for position, name in enumerate(FAMILY_ORDER)}
    ordered = sorted(families, key=lambda name: (name == "Reference", rank.get(name, len(rank)), name))
    return {"families": [{"name": name, "profiles": families[name]} for name in ordered],
            "coming_soon": [name for name in PLANNED if name not in families]}


@router.post("/run")
def run(req: RunReq):
    def action():
        work = None if req.work_per_iter is None else [req.work_per_iter]
        profile = _check_request(req.profile_id, req.working_set_bytes, req.mode, work)
        settings = _oryon_arguments(req, profile, req.mode)
        source, entry = prepare(req.cpp_code)
        view = _engine(profile).simulate_kernel(source, req.profile_id, work=req.work_per_iter,
                                                working_set_bytes=req.working_set_bytes, **settings)
        extra = {"arch": "x86_64", "calibration_badge": X86_BADGE} if _is_x86(profile) else {}
        if _is_oryon(profile):
            extra = {"arch": "aarch64", "family": "snapdragon", "calibration_badge": ORYON_BADGE}
        return {**view, "entry": entry, **extra}

    return _guarded(action)


@router.post("/compare")
def compare(req: CompareReq):
    def action():
        if req.work_per_iter is not None and len(req.work_per_iter) != 2:
            raise Rejected("work_per_iter must be [original, optimized]")
        profile = _check_request(req.profile_id, req.working_set_bytes, req.mode, req.work_per_iter)
        settings = _oryon_arguments(req, profile, req.mode)
        original, original_entry = prepare(req.original_cpp)
        optimized, optimized_entry = prepare(req.optimized_cpp)
        result = _engine(profile).compare(
            original, optimized, req.profile_id, working_set_bytes=req.working_set_bytes,
            work_per_iter=tuple(req.work_per_iter) if req.work_per_iter else None, **settings)
        card = result["verification_card"]
        extra = {"trace": result["trace"]} if req.include_trace else {}
        if result.get("approximations"):  # absent when the model made none
            extra["approximations"] = result["approximations"]
        if _is_x86(profile):
            extra.update(arch="x86_64", calibration_badge=X86_BADGE, advisories=result["advisories"],
                         hazards={"before": result["original"]["hazards"], "after": result["optimized"]["hazards"]},
                         cache={"before": result["original"]["cache"], "after": result["optimized"]["cache"]})
        if _is_oryon(profile):
            extra.update(arch="aarch64", family="snapdragon", calibration_badge=ORYON_BADGE,
                         advisories=result["advisories"], oryon=result["oryon"],
                         hazards={"before": result["original"]["hazards"], "after": result["optimized"]["hazards"]})
        return {
            "profile": result["profile"], "mode": req.mode,
            "speedup_range": card["predicted_speedup_range"],
            "speedup_band_pct": card["speedup_band_pct"],
            "speedup_band_source": card["speedup_band_source"],
            "directional_confidence": card["directional_confidence"],
            "direction": "faster" if result["speedup"] > 1 else "slower" if result["speedup"] < 1 else "same",
            "bottleneck_before": card["bottleneck_before"],
            "bottleneck_after": card["bottleneck_after"],
            "cyclone_baseline_comparison": card["cyclone_comparison"],
            "calibration_summary": card["calibration"],
            "calibration_note": card["calibration_note"],
            "functional_status": card["functional_status"],
            "memory_warnings": card["memory_warnings"],
            "roofline": card["roofline"],
            "entry": {"original": original_entry, "optimized": optimized_entry},
            "pipelines": result["pipelines"],
            "warnings": result["warnings"],
            **extra,
        }

    return _guarded(action)
