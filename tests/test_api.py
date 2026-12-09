"""Hosted service: replay two days through the API on SQLite and check scoring, alerts and auth."""
import os, importlib
import pytest

pytest.importorskip("fastapi"); pytest.importorskip("onnxruntime")


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    db = tmp_path_factory.mktemp("db") / "t.db"
    os.environ.update(DATABASE_URL=f"sqlite:///{db}", ADMIN_TOKEN="adm", DEVICE_TOKENS="pi-1:tok", REPLAY_INTERVAL_S="0")
    from fastapi.testclient import TestClient
    import backend.app.db as dbm; importlib.reload(dbm)
    import backend.app.main as m; importlib.reload(m)
    with TestClient(m.app) as c:
        yield c


def test_replay_scores_every_record(client):
    for _ in range(2):
        r = client.post("/api/replay/step?n=96", headers={"x-admin-token": "adm"}).json()
        assert r["stored"] == r["processed"] == 96
    rows = client.get("/api/series?hours=48").json()
    assert len(rows) == 192 and all(x["status"] in (0, 1, 2) for x in rows)


def test_auth(client):
    assert client.post("/api/replay/step", headers={"x-admin-token": "bad"}).status_code == 401
    body = {"device_id": "pi-1", "records": [{"ts": "2024-06-01T12:00:00", "G": 800, "Ta": 30, "T1": 35, "T3": 38}]}
    assert client.post("/api/ingest", json=body, headers={"x-device-token": "nope"}).status_code == 401
    assert client.post("/api/ingest", json=body, headers={"x-device-token": "tok"}).json()["stored"] == 1
