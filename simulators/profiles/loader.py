"""Registry of CPU profiles: every *.json next to this file plus the x86-64 and Oryon sets, schema-validated."""
import copy
import json
from functools import lru_cache
from pathlib import Path

from jsonschema import Draft202012Validator

PROFILE_DIR = Path(__file__).resolve().parent
SCHEMA_PATH = PROFILE_DIR.parent / "schemas" / "cpu_profile.schema.json"


class ProfileError(ValueError):
    """A profile file is malformed or internally inconsistent."""


@lru_cache(maxsize=1)
def _validator() -> Draft202012Validator:
    schema = json.loads(SCHEMA_PATH.read_text())
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def validate_profile(profile: dict) -> None:
    errors = sorted(_validator().iter_errors(profile), key=lambda e: list(map(str, e.path)))
    if errors:
        detail = "; ".join(f"{'/'.join(map(str, e.path)) or '<root>'}: {e.message}" for e in errors[:5])
        raise ProfileError(f"{profile.get('id', '<no id>')}: {detail}")

    # Cross-references that JSON Schema cannot express.
    ids = [p["id"] for p in profile["ports"]]
    if len(set(ids)) != len(ids) or [p["index"] for p in profile["ports"]] != list(range(len(ids))):
        raise ProfileError(f"{profile['id']}: port ids must be unique and indices contiguous from 0")
    used = {port for c in profile["instruction_classes"].values() for port in c["ports"]}
    used |= {pipe["port"] for pipe in profile["memory"]["lsu"]["pipes"]}
    if used - set(ids):
        raise ProfileError(f"{profile['id']}: unknown ports referenced: {sorted(used - set(ids))}")


@lru_cache(maxsize=1)
def _registry() -> dict:
    registry = {}
    for path in sorted(PROFILE_DIR.glob("*.json")):
        try:
            profile = json.loads(path.read_text())
        except json.JSONDecodeError as exc:
            raise ProfileError(f"{path.name}: invalid JSON: {exc}") from exc
        validate_profile(profile)
        if profile["id"] != path.stem:
            raise ProfileError(f"{path.name}: id {profile['id']!r} must match the filename")
        registry[profile["id"]] = profile
    # imported here: both import this module
    from simulators.oryon import profile_loader as oryon
    from simulators.x86 import profile_loader as x86

    for family in (x86, oryon):
        for profile_id in family.list_profiles():
            registry[profile_id] = family.get_profile(profile_id)  # base schema plus the family's extension
    return registry


def reload() -> None:
    _registry.cache_clear()
    _validator.cache_clear()


def list_profiles(include_stubs: bool = False) -> list:
    """Ids of the modelled processors; stubs are resolvable by name but listed only on request."""
    return sorted(pid for pid, p in _registry().items() if include_stubs or p.get("lifecycle") != "stub")


def get_profile(name: str) -> dict:
    """Look up by id ('apple_m4_everest'), mcpu ('apple-m4') or alias. Returns a private copy."""
    registry = _registry()
    profile = registry.get(name) or next(
        (p for p in registry.values() if name == p["isa"]["mcpu"] or name in p.get("aliases", ())), None)
    if profile is None:
        raise KeyError(f"unknown CPU profile {name!r}; available: {', '.join(list_profiles())}")
    return copy.deepcopy(profile)
