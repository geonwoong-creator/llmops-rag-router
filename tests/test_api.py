from fastapi.testclient import TestClient
from src.app import app


def test_health_check():
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "healthy"
    assert body["model_loaded"] is True


def test_predict_billing():
    with TestClient(app) as client:
        response = client.post(
            "/predict",
            json={"text": "I was charged twice for my subscription"},
        )
    assert response.status_code == 200
    body = response.json()
    assert body["category"] == "billing"
    assert 0.0 <= body["confidence"] <= 1.0


def test_predict_technical():
    with TestClient(app) as client:
        response = client.post(
            "/predict",
            json={"text": "The API returns a 500 internal server error"},
        )
    assert response.status_code == 200
    body = response.json()
    assert body["category"] == "technical"
    assert 0.0 <= body["confidence"] <= 1.0


def test_predict_empty_text_rejected():
    with TestClient(app) as client:
        response = client.post("/predict", json={"text": ""})
    assert response.status_code == 422


def test_ask_invalid_top_k_rejected():
    with TestClient(app) as client:
        response = client.post(
            "/ask",
            json={"question": "What are your hours?", "top_k": 10},
        )
    assert response.status_code == 422
