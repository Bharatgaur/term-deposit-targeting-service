from fastapi.testclient import TestClient

from api import app

client = TestClient(app)

GOOD = {
    "age": 40,
    "job": "admin.",
    "marital": "married",
    "education": "university.degree",
    "default": "no",
    "housing": "yes",
    "loan": "no",
    "contact": "cellular",
    "month": "may",
    "day_of_week": "mon",
    "campaign": 1,
    "pdays": 999,
    "previous": 0,
    "poutcome": "nonexistent",
}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_predict_returns_score():
    r = client.post("/predict", json=GOOD)
    assert r.status_code == 200
    assert 0 <= r.json()["score"] <= 1


def test_rejects_young_age():
    r = client.post("/predict", json={**GOOD, "age": 5})
    assert r.status_code == 422


def test_rejects_unknown_job():
    r = client.post("/predict", json={**GOOD, "job": "astronaut"})
    assert r.status_code == 422