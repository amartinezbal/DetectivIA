from pathlib import Path

from fastapi.testclient import TestClient

from detectivia_backend import main


def test_health_and_cases(monkeypatch) -> None:
    monkeypatch.setattr(main, "CASES_DIR", Path(__file__).resolve().parents[2] / "data" / "cases")
    client = TestClient(main.app)
    assert client.get("/health").json()["status"] == "ok"
    cases = client.get("/cases").json()
    assert cases[0]["id"] == "ashcombe_manor"
    assert "truth" not in cases[0]
