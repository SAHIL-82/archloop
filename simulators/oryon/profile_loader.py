"""Registry of Qualcomm Oryon profiles. Each is a base-schema CPU profile plus one `oryon_ext` block.

`simulators.profiles.loader` includes these in the public registry; the Oryon-only checks live here.
"""
import copy
import json
from functools import lru_cache
from pathlib import Path

from jsonschema import Draft202012Validator

from simulators.profiles.loader import ProfileError, validate_profile as validate_base_profile

ORYON_DIR = Path(__file__).resolve().parent
PROFILE_DIR = ORYON_DIR / "profiles"
EXT_SCHEMA_PATH = ORYON_DIR / "schemas" / "oryon_ext.schema.json"


@lru_cache(maxsize=1)
def _ext_validator() -> Draft202012Validator:
    schema = json.loads(EXT_SCHEMA_PATH.read_text())
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def validate_profile(profile: dict) -> None:
    base = {k: v for k, v in profile.items() if k != "oryon_ext"}
    validate_base_profile(base)
    if "oryon_ext" not in profile:
        raise ProfileError(f"{profile['id']}: missing oryon_ext")
    ext = profile["oryon_ext"]
    errors = sorted(_ext_validator().iter_errors(ext), key=lambda e: list(map(str, e.path)))
    if errors:
        detail = "; ".join(f"{'/'.join(map(str, e.path)) or '<oryon_ext>'}: {e.message}" for e in errors[:5])
        raise ProfileError(f"{profile['id']}: {detail}")
    if profile["isa"]["arch"] != "aarch64":
        raise ProfileError(f"{profile['id']}: not an aarch64 profile")
    both = set(ext["features"]["disabled"]) & (set(ext["features"]["enabled"]) | set(profile["isa"]["extensions"]))
    if both:
        raise ProfileError(f"{profile['id']}: features both enabled and disabled: {sorted(both)}")
    topology = ext["topology"]
    if topology["cores"] != topology["clusters"] * topology["cores_per_cluster"] + topology["efficiency_cores"]:
        raise ProfileError(f"{profile['id']}: core count does not match the cluster layout")


def list_profiles() -> list:
    return sorted(path.stem for path in PROFILE_DIR.glob("*.json"))


def get_profile(name: str) -> dict:
    """Look up by id, alias ('snapdragon-x-elite') or mcpu ('oryon-1'). Returns a private copy."""
    for pid in list_profiles():
        profile = json.loads((PROFILE_DIR / f"{pid}.json").read_text())
        if name in (pid, profile["isa"]["mcpu"], *profile.get("aliases", [])):
            validate_profile(profile)
            if profile["id"] != pid:
                raise ProfileError(f"{pid}.json: id {profile['id']!r} must match the filename")
            return copy.deepcopy(profile)
    raise KeyError(f"unknown Oryon profile {name!r}; available: {', '.join(list_profiles())}")
