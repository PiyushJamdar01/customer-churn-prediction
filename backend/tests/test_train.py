
"""
Customer Churn Prediction - Model Training API Tests

Purpose:
Tests the POST /train endpoint to verify:
1. Successful model training using an uploaded CSV.
2. Missing required CSV columns return HTTP 422.
3. Training response contains model metrics and version.
"""

import pytest

from fastapi.testclient import TestClient

from app.main import app
from app.api.routes import train as train_route


CSV_CONTENT = (
    "customer_id,gender,senior_citizen,tenure_months,"
    "contract,internet_service,monthly_charges,total_charges,"
    "num_support_calls,late_payments,payment_method,"
    "retention_call_outcome,churned\n"
    "C_TEST,Male,0,12,Month-to-month,Fiber optic,89.5,"
    "1074,3,2,UPI,Not contacted,Yes\n"
)


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_train_endpoint_successfully(client, monkeypatch):
    """Test successful model training using an uploaded CSV."""

    def mock_train(df):
        return {
            "status": "trained",
            "metrics": {
                "roc_auc": 0.79,
                "precision_at_20pct": 0.56
            },
            "rows_used": len(df)
        }

    monkeypatch.setattr(
        train_route,
        "train_model_from_dataframe",
        mock_train
    )

    monkeypatch.setattr(
        train_route,
        "reload_model_artifact",
        lambda: {
            "model_version": "test-model-v1"
        }
    )

    response = client.post(
        "/train",
        files={
            "file": (
                "customers.csv",
                CSV_CONTENT,
                "text/csv"
            )
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "trained"
    assert data["model_version"] == "test-model-v1"
    assert data["rows_used"] == 1
    assert data["metrics"]["roc_auc"] == 0.79


def test_train_endpoint_missing_columns(client):
    """Test training endpoint with missing required CSV columns."""

    invalid_csv = (
        "customer_id,churned\n"
        "C_TEST,Yes\n"
    )

    response = client.post(
        "/train",
        files={
            "file": (
                "invalid.csv",
                invalid_csv,
                "text/csv"
            )
        }
    )

    assert response.status_code == 422

    data = response.json()

    assert "missing_columns" in data["detail"]
