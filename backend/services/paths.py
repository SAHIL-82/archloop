from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ENGINE = ROOT / "engine"
BUILD = ENGINE / "build"
INCLUDE = ENGINE / "include"
CANDIDATE = INCLUDE / "candidate_kernel.hpp"
DATASETS = ROOT / "datasets"
HISTORY = ROOT / "benchmarks" / "history.json"
PROFILES = ROOT / "backend" / "config" / "target_profiles.json"
