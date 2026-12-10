"""Registry of x86-64 profiles. Each is a base-schema CPU profile plus one `x86_ext` block.

Separate from `simulators.profiles.loader` so the AArch64 registry and the public API stay
unchanged until the x86 engine exists.
"""
import copy
import json
from functools import lru_cache
from pathlib import Path

from jsonschema import Draft202012Validator

from simulators.profiles.loader import ProfileError, validate_profile as validate_base_profile

X86_DIR = Path(__file__).resolve().parent
PROFILE_DIR = X86_DIR / "profiles"
EXT_SCHEMA_PATH = X86_DIR / "schemas" / "x86_ext.schema.json"


@lru_cache(maxsize=1)
def _ext_validator() -> Draft202012Validator:
    schema = json.loads(EXT_SCHEMA_PATH.read_text())
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def validate_profile(profile: dict) -> None:
    base = {k: v for k, v in profile.items() if k != "x86_ext"}
    validate_base_profile(base)
    if "x86_ext" not in profile:
        raise ProfileError(f"{profile['id']}: missing x86_ext")
    errors = sorted(_ext_validator().iter_errors(profile["x86_ext"]), key=lambda e: list(map(str, e.path)))
    if errors:
        detail = "; ".join(f"{'/'.join(map(str, e.path)) or '<x86_ext>'}: {e.message}" for e in errors[:5])
        raise ProfileError(f"{profile['id']}: {detail}")
    if profile["isa"]["arch"] != "x86_64":
        raise ProfileError(f"{profile['id']}: not an x86_64 profile")


def list_profiles() -> list:
    return sorted(path.stem for path in PROFILE_DIR.glob("*.json"))


def get_profile(name: str) -> dict:
    """Look up by id ('amd_zen5') or -march name ('znver5'). Returns a private copy."""
    for pid in list_profiles():
        profile = json.loads((PROFILE_DIR / f"{pid}.json").read_text())
        if name in (pid, profile["isa"]["mcpu"]):
            validate_profile(profile)
            if profile["id"] != pid:
                raise ProfileError(f"{pid}.json: id {profile['id']!r} must match the filename")
            return copy.deepcopy(profile)
    raise KeyError(f"unknown x86 profile {name!r}; available: {', '.join(list_profiles())}")
