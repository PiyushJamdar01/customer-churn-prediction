
"""
Customer Churn Prediction
Prediction Service Module

Responsibilities:
1. Receive validated customer information.
2. Load the trained ML model.
3. Generate churn predictions.
4. Store prediction records in SQLite.
5. Return prediction results.
"""

from typing import Any, Mapping

from sqlalchemy.orm import Session

from app.ml.predict import (
    load_model_artifact,
    predict_customer
)

from app.database.models import PredictionHistory


# ============================================================
# 1. MODEL ARTIFACT CACHE
# ============================================================

# Keep the loaded model in memory instead of loading it
# from disk for every prediction.

_model_artifact = None


def get_model_artifact(force_reload: bool = False) -> dict:
    """
    Get the currently loaded model artifact.

    If the model is not loaded, load it from disk.

    force_reload=True loads the latest saved model.
    """

    global _model_artifact

    if _model_artifact is None or force_reload:
        _model_artifact = load_model_artifact()

    return _model_artifact


def reload_model_artifact() -> dict:
    """
    Reload the latest trained model.

    This function will be used after model retraining.
    """

    return get_model_artifact(force_reload=True)


# ============================================================
# 2. PREDICT AND STORE CUSTOMER INFORMATION
# ============================================================

def predict_and_store(
    db: Session,
    customer_data: Mapping[str, Any]
) -> dict:
    """
    Generate a churn prediction and store it in the database.

    Parameters:
        db:
            Active SQLAlchemy database session.

        customer_data:
            Validated customer information.

    Returns:
        Dictionary containing prediction results and history ID.
    """

    # --------------------------------------------------------
    # 2.1 Get the currently loaded model
    # --------------------------------------------------------

    artifact = get_model_artifact()

    # --------------------------------------------------------
    # 2.2 Generate customer churn prediction
    # --------------------------------------------------------

    prediction_result = predict_customer(
        customer_data=customer_data,
        model_artifact=artifact
    )

    # --------------------------------------------------------
    # 2.3 Prepare database record
    # --------------------------------------------------------

    history_record = PredictionHistory(
        customer_id=customer_data.get("customer_id"),

        input_data=dict(customer_data),

        churn_probability=prediction_result["churn_probability"],

        churn_prediction=prediction_result["churn_prediction"],

        model_version=prediction_result["model_version"]
    )

    # --------------------------------------------------------
    # 2.4 Save prediction to database
    # --------------------------------------------------------

    try:
        db.add(history_record)

        db.commit()

        db.refresh(history_record)

    except Exception:
        db.rollback()
        raise

    # --------------------------------------------------------
    # 2.5 Return prediction result
    # --------------------------------------------------------

    return {
        **prediction_result,
        "history_id": history_record.id
    }
