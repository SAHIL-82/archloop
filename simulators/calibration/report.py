"""Where the calibration report lives and how the Verification Card reads it."""
import json
import os
from pathlib import Path

ENV_VAR = "ARCHLOOP_CALIBRATION_REPORT"
DEFAULT_PATH = Path(__file__).with_name("calibration_report.json")


def report_path() -> Path:
    return Path(os.environ.get(ENV_VAR) or DEFAULT_PATH)


def summary_for(profile_id: str):
    """Headline numbers of a report for this profile, or None. A bad file is the same as no file."""
    try:
        report = json.loads(report_path().read_text())
        if report["profile"] != profile_id:
            return None
        m = report["metrics"]
        summary = {
            "host": str(report["host"]["brand"]),
            "mode": str(report["mode"]),
            "date": str(report["generated"])[:10],
            "kernels": int(m["kernels"]),
            "mape_l1_compute_pct": float(m["mape_l1_compute_pct"]),
            "mape_all_pct": float(m["mape_all_pct"]),
            "kendall_tau": float(m["kendall_tau"]),
            "directional_correct": int(m["directional_correct"]),
            "directional_pairs": int(m["directional_pairs"]),
            "cyclone_mape_l1_compute_pct": (None if m.get("cyclone_mape_l1_compute_pct") is None
                                            else float(m["cyclone_mape_l1_compute_pct"])),
        }
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return summary


def sentence(s: dict) -> str:
    return (f"Calibration of this profile on {s['host']} ({s['mode']}, {s['date']}, {s['kernels']} reference "
            f"kernels): MAPE {s['mape_l1_compute_pct']:.0f}% on L1 compute kernels, {s['mape_all_pct']:.0f}% on all; "
            f"Kendall tau {s['kendall_tau']:.2f}; direction right on {s['directional_correct']}/"
            f"{s['directional_pairs']} optimization pairs.")
