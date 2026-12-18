
"""
Customer Churn Prediction - Prediction History API Tests

Purpose:
Tests the GET /predictions endpoint to verify:
1. Retrieval of recent customer predictions.
2. Newest predictions appear first.
3. Empty prediction history returns an empty list.

Uses an isolated in-memory SQLite database for testing.
"""

import pytest

from datetime import datetime, timedelta

from fastapi.testclient import TestClient

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.main import app
from app.database.connection import Base, get_db
from app.database.models import PredictionHistory


@pytest.fixture
def test_db():
    """Create a temporary SQLite database for testing."""

    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool
    )

    TestingSessionLocal = sessionmaker(
        autocommit=False,
        autoflush=False,
        bind=engine
    )

    Base.metadata.create_all(bind=engine)

    db = TestingSessionLocal()

    def override_get_db():
        yield db

    app.dependency_overrides[get_db] = override_get_db

    yield db

    app.dependency_overrides.clear()

    db.close()
    Base.metadata.drop_all(bind=engine)
    engine.dispose()


@pytest.fixture
def client(test_db):
    with TestClient(app) as test_client:
        yield test_client


def test_get_prediction_history(client, test_db):
    """Test retrieving the most recent customer predictions."""

    old_time = datetime(2026, 12, 17, 10, 0, 0)
    new_time = old_time + timedelta(minutes=10)

    old_prediction = PredictionHistory(
        customer_id="C_OLD",
        input_data={"gender": "Male"},
        churn_probability=0.25,
        churn_prediction="No",
        model_version="test-v1",
        created_at=old_time
    )

    new_prediction = PredictionHistory(
        customer_id="C_NEW",
        input_data={"gender": "Female"},
        churn_probability=0.85,
        churn_prediction="Yes",
        model_version="test-v1",
        created_at=new_time
    )

    test_db.add_all([
        old_prediction,
        new_prediction
    ])

    test_db.commit()

    response = client.get("/predictions?limit=10")

    assert response.status_code == 200

    data = response.json()

    assert data["total_records"] == 2
    assert len(data["predictions"]) == 2

    assert data["predictions"][0]["customer_id"] == "C_NEW"
    assert data["predictions"][1]["customer_id"] == "C_OLD"


def test_get_prediction_history_when_empty(client):
    """Test prediction history when no records exist."""

    response = client.get("/predictions")

    assert response.status_code == 200

    data = response.json()

    assert data["total_records"] == 0
    assert data["predictions"] == []
