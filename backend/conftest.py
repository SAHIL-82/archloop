import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))


@pytest.fixture(autouse=True)
def _isolate_runtime_state(tmp_path, monkeypatch):
    """Failure log and run history go to temp paths, never the repo's runtime state."""
    monkeypatch.setenv("ARCHLOOP_FAILURES_PATH", str(tmp_path / "failures.jsonl"))
    from services import orchestrator
    monkeypatch.setattr(orchestrator, "HISTORY", tmp_path / "history.json")
