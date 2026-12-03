"""Tests for the FastAPI app (app.py)."""

import os

import pytest
from fastapi.testclient import TestClient

from app import MODEL_PATH, Patient, app

EXAMPLE = Patient.model_config["json_schema_extra"]["examples"][0]

needs_model = pytest.mark.skipif(not os.path.exists(MODEL_PATH), reason="no trained model")


@pytest.fixture
def client():
    with TestClient(app) as c:  # "with" runs the startup that loads the model
        yield c


@needs_model
def test_home(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["model_loaded"] is True


@needs_model
def test_predict(client):
    response = client.post("/predict", json=EXAMPLE)
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] in (0, 1)
    assert body["label"] in ("Readmis", "Non readmis")
    assert 0 <= body["proba_readmis"] <= 1


def test_predict_missing_field(client):
    patient = {k: v for k, v in EXAMPLE.items() if k != "insulin"}
    assert client.post("/predict", json=patient).status_code == 422


def test_predict_invalid_value(client):
    assert client.post("/predict", json={**EXAMPLE, "insulin": "Maybe"}).status_code == 422
