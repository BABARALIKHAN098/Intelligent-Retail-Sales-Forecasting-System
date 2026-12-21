import pyotp
import pytest
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient
from sqlalchemy import update, select

from app import create_app
from tests.test_prediction_api import service, row
from workspace import hasher
from workspace_db import accounts, metadata, database, seed, events

password = "only for tests"


@pytest.fixture
def web(tmp_path, monkeypatch, service):
    monkeypatch.setenv("RETAIL_DATABASE", f"sqlite:///{tmp_path}/test.db")
    monkeypatch.setenv("RETAIL_ORIGIN", "https://testserver")
    monkeypatch.setenv("RETAIL_KEY", Fernet.generate_key().decode())
    engine = database()
    metadata.create_all(engine)
    with engine.begin() as db:
        seed(db)
        for role in ("planner", "administrator", "analyst"):
            db.execute(accounts.insert().values(email=role+"@example.org", role=role,
                       grants=[["S", "A"]], password=hasher.hash(password)))
    with TestClient(create_app(lambda: service), base_url="https://testserver",
                    headers={"X-Retail": "1"}) as client:
        yield client, engine


def login(c, role):
    return c.post("/api/login", json={"email": role+"@example.org", "password": password}).json()


def agree(c):
    ids = [doc["id"] for doc in c.get("/api/documents").json()["documents"]]
    data = {"action": "agree", "versions": ids, "accepted": ids}
    assert c.post("/api/policies", json=data).status_code == 200
    assert c.post("/api/policies", json=data).status_code == 200


def test_access(web):
    c, engine = web
    pair = {"store_id": "S", "item_id": "A"}
    assert c.get("/health").json() == {"status": "ready"}
    assert c.post("/predict", json=pair).status_code == 401
    assert c.post("/api/login", headers={"Origin": "https://elsewhere.test"}, json={}).status_code == 403
    assert not login(c, "planner")["challenge"]
    assert c.post("/predict", json=pair).status_code == 403
    assert c.post("/api/policies", json={"action": "agree", "versions": []}).status_code == 409
    agree(c)
    with engine.connect() as db:
        assert len(db.execute(select(events)).all()) == 2
    assert c.get("/api/catalog").json()["series"] == [["S", "A"]]
    assert c.post("/predict", json=pair).status_code == 200
    assert c.post("/predict", json=dict(pair,item_id="B")).status_code == 404
    assert c.get("/api/admin").status_code == 403
    assert c.post("/predict/features", json={"rows":[row()]}).status_code == 403
    c.post("/api/logout")
    assert c.get("/api/catalog").status_code == 401
    login(c,"analyst")
    agree(c)
    assert c.post("/predict/features", json={"rows":[row(),dict(row(),store_id="T")]}).status_code == 404
    with engine.begin() as db:
        db.execute(update(accounts).values(disabled=True))
    assert c.get("/api/catalog").status_code == 401


def test_mfa(web):
    c, _ = web
    assert login(c,"administrator")["challenge"]
    assert c.get("/api/admin").status_code == 401
    key = c.get("/api/me").json()["key"]
    assert c.post("/api/verify", json={"code":pyotp.TOTP(key).now()}).status_code == 200
    agree(c)
    assert c.get("/api/admin").status_code == 200


def test_reset_is_single_use_and_revokes_sessions(web, monkeypatch):
    c, _ = web
    monkeypatch.setenv("RETAIL_SMTP", "local.test")
    import workspace
    sent = []
    monkeypatch.setattr(workspace, "send_link", lambda address, code: sent.append(code))
    login(c, "planner")
    known = c.post("/api/recover", json={"email": "planner@example.org"})
    unknown = c.post("/api/recover", json={"email": "unknown@example.org"})
    assert known.json() == unknown.json()
    assert len(sent) == 1
    body = {"token": sent[0], "password": "replacement test password"}
    assert c.post("/api/reset", json=body).status_code == 200
    assert c.post("/api/reset", json=body).status_code == 400
    assert c.get("/api/me").status_code == 401


def test_decline_and_production_checks(web, monkeypatch):
    c, _ = web
    login(c, "planner")
    ids = [d["id"] for d in c.get("/api/documents").json()["documents"]]
    assert c.post("/api/policies", json={"action":"decline", "versions":ids}).status_code == 200
    assert c.get("/api/me").status_code == 401
    monkeypatch.setenv("RETAIL_PRODUCTION", "1")
    assert c.get("/health").status_code == 503

