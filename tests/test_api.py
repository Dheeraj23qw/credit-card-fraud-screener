import pytest
from fastapi.testclient import TestClient

from fraud_screener.api import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok"}


def test_model_info(client):
    body = client.get("/v1/model").json()
    assert body["model_version"] != "unversioned"
    assert 0 < body["threshold"] <= 1
    assert body["test_metrics"]["pr_auc"] > 0.85


def test_screen(client, risky_tx):
    r = client.post("/v1/screen", json={"transaction": risky_tx})
    assert r.status_code == 200
    body = r.json()
    assert body["decision"] == "DECLINE" and body["risk_drivers"] and body["model_version"]
    assert r.headers["x-request-id"]


def test_screen_rejects_invalid(client, normal_tx):
    normal_tx["Hour_of_Day"] = 30
    assert client.post("/v1/screen", json={"transaction": normal_tx}).status_code == 422
    assert client.post("/v1/screen", json={"transaction": normal_tx | {"Hour_of_Day": 1}, "threshold": 2}).status_code == 422


def test_batch(client, risky_tx, normal_tx):
    r = client.post("/v1/screen/batch", json={"transactions": [normal_tx, risky_tx]})
    assert r.status_code == 200
    assert [x["decision"] for x in r.json()["results"]] == ["APPROVE", "DECLINE"]


def test_batch_limits(client, normal_tx):
    assert client.post("/v1/screen/batch", json={"transactions": []}).status_code == 422
