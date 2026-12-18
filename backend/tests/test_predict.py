
"""
Customer Churn Prediction - Prediction API Tests

Purpose:
Tests the POST /predict endpoint to verify:
1. Successful customer churn prediction.
2. Invalid customer input returns HTTP 422.
3. Prediction response contains the required fields.
"""

import pytest

from fastapi.testclient import TestClient

from app.main import app
from app.api.routes import predict as predict_route


@pytest.fixture
def client():
    """Create a test client for the FastAPI application."""

    with TestClient(app) as test_client:
        yield test_client


def test_predict_endpoint_successfully(client, monkeypatch):
    """Test successful customer churn prediction."""

    # Mock the prediction service to avoid using the actual ML model.
    def mock_predict_and_store(db, customer_data):
        return {
            "churn_probability": 0.82,
            "churn_prediction": "Yes",
            "model_version": "test-model-v1",
            "history_id": 1
        }

    monkeypatch.setattr(
        predict_route,
        "predict_and_store",
        mock_predict_and_store
    )

    # Send customer information to the prediction endpoint.
    response = client.post(
        "/predict",
        json={
            "customer_id": "C_TEST",
            "gender": "Male",
            "senior_citizen": 0,
            "tenure_months": 12,
            "contract": "Month-to-month",
            "internet_service": "Fiber optic",
            "monthly_charges": 89.50,
            "total_charges": 1074.00,
            "num_support_calls": 3,
            "late_payments": 2,
            "payment_method": "UPI",
            "retention_call_outcome": "Not contacted"
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["churn_probability"] == 0.82
    assert data["churn_prediction"] == "Yes"
    assert data["model_version"] == "test-model-v1"

    # Verify that the API returns only the required response fields.
    assert set(data.keys()) == {
        "churn_probability",
        "churn_prediction",
        "model_version"
    }


def test_predict_endpoint_invalid_input(client):
    """Test prediction endpoint with invalid customer input."""

    # Send an unsupported field.
    response = client.post(
        "/predict",
        json={
            "unknown_field": "invalid value"
        }
    )

    # Pydantic validation should reject the input.
    assert response.status_code == 422

    data = response.json()

    assert "detail" in data
