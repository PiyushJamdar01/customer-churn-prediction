
"""
Customer Churn Prediction - Health API Tests

Purpose:
Tests the GET /health endpoint to verify:
1. API health status when the ML model is loaded.
2. API health status when the ML model is unavailable.

Uses pytest, FastAPI TestClient, and monkeypatch for testing.
"""

import pytest

from fastapi.testclient import TestClient

from app.main import app
from app.api.routes import health


@pytest.fixture
def client():
    """
    Create a test client for the FastAPI application.
    """

    with TestClient(app) as test_client:
        yield test_client


def test_health_endpoint_when_model_is_loaded(client, monkeypatch):
    """
    Test health endpoint when the ML model is available.
    """

    monkeypatch.setattr(
        health,
        "get_model_artifact",
        lambda: {
            "model_version": "test-model-v1"
        }
    )

    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"
    assert data["service"] == "Customer Churn Prediction API"
    assert data["model_loaded"] is True
    assert data["model_version"] == "test-model-v1"
    assert "timestamp" in data


def test_health_endpoint_when_model_is_unavailable(client, monkeypatch):
    """
    Test health endpoint when the ML model is unavailable.
    """

    def mock_missing_model():
        raise FileNotFoundError("Model artifact not found")

    monkeypatch.setattr(
        health,
        "get_model_artifact",
        mock_missing_model
    )

    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"
    assert data["model_loaded"] is False
    assert data["model_version"] is None
