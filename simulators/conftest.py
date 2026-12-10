import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture(autouse=True)
def _no_local_calibration_report(tmp_path, monkeypatch):
    """Tests must not depend on whatever this machine last measured."""
    monkeypatch.setenv("ARCHLOOP_CALIBRATION_REPORT", str(tmp_path / "absent.json"))
