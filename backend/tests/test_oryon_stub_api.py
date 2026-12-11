"""The Oryon profile stub is registered but must not be offered or simulated by the API."""
import pytest
from fastapi.testclient import TestClient

from main import app

client = TestClient(app)
KERNEL = "void f(float* y, long n) { for (long i = 0; i < n; ++i) y[i] += 1.0f; }"


def test_stub_is_not_listed():
    body = client.get("/api/simulator/profiles").json()
    assert "oryon_x1e_80_100" not in [p["id"] for f in body["families"] for p in f["profiles"]]
    assert "Snapdragon X Elite" in body["coming_soon"]


@pytest.mark.parametrize("name", ["oryon_x1e_80_100", "snapdragon-x-elite", "oryon-1"])
def test_stub_cannot_be_simulated(name):
    r = client.post("/api/simulator/run", json={"profile_id": name, "cpp_code": KERNEL})
    assert r.status_code == 400 and "not modelled yet" in r.json()["error"]
