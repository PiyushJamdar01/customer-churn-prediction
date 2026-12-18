"""
Customer Churn Prediction
Model Prediction Module

Responsibilities:
1. Load the saved model artifact.
2. Receive customer information.
3. Clean customer input.
4. Predict churn probability.
5. Return prediction results.
"""

from pathlib import Path
from typing import Any, Mapping

import joblib
import pandas as pd

from app.ml.preprocessing import clean_features


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

# Find the backend directory.
BACKEND_DIR = Path(__file__).resolve().parents[2]

# Saved model location.
ARTIFACT_PATH = (
    BACKEND_DIR / "artifacts" / "churn_model.joblib"
)


# ============================================================
# 2. LOAD TRAINED MODEL
# ============================================================

def load_model_artifact(
    artifact_path=ARTIFACT_PATH
) -> dict:
    """
    Load the trained model and its metadata
    from the saved joblib artifact.
    """

    artifact_path = Path(artifact_path)

    if not artifact_path.exists():
        raise FileNotFoundError(
            f"Model artifact not found: {artifact_path}. "
            "Please train the model first."
        )

    # Load saved artifact.
    artifact = joblib.load(artifact_path)

    # Check required artifact information.
    required_keys = [
        "model",
        "model_type",
        "model_version"
    ]

    for key in required_keys:

        if key not in artifact:
            raise ValueError(
                f"Invalid model artifact: missing '{key}'"
            )

    print("Model loaded successfully!")

    print("Model type:", artifact["model_type"])

    print("Model version:", artifact["model_version"])

    return artifact


# ============================================================
# 3. PREDICT CUSTOMER CHURN
# ============================================================

def predict_customer(
    customer_data: Mapping[str, Any],
    model_artifact=None
) -> dict:
    """
    Predict churn probability for one customer.

    Parameters:
        customer_data:
            Customer information received from the API.

        model_artifact:
            Previously loaded model artifact.
            When omitted, the artifact is loaded from disk.

    Returns:
        Dictionary containing churn probability,
        churn prediction and model version.
    """

    # --------------------------------------------------------
    # 3.1 Load model if not already provided
    # --------------------------------------------------------

    if model_artifact is None:

        model_artifact = load_model_artifact()

    if not isinstance(customer_data, Mapping):

        raise TypeError(
            "Customer data must be a dictionary or mapping."
        )

    # --------------------------------------------------------
    # 3.2 Convert customer information into DataFrame
    # --------------------------------------------------------

    customer_df = pd.DataFrame(
        [dict(customer_data)]
    )

    # --------------------------------------------------------
    # 3.3 Clean customer information
    # --------------------------------------------------------

    cleaned_customer = clean_features(
        customer_df
    )

    # --------------------------------------------------------
    # 3.4 Generate churn probability
    # --------------------------------------------------------

    model = model_artifact["model"]

    probabilities = model.predict_proba(
        cleaned_customer
    )

    # Find the probability column for class 1 (churn).
    classes = list(model.classes_)

    if 1 not in classes:
        raise ValueError(
            "The trained model does not contain churn class 1."
        )

    churn_class_index = classes.index(1)

    churn_probability = float(
        probabilities[0][churn_class_index]
    )

    # --------------------------------------------------------
    # 3.5 Convert probability into Yes/No prediction
    # --------------------------------------------------------

    prediction_threshold = 0.50

    churn_prediction = (
        "Yes"
        if churn_probability >= prediction_threshold
        else "No"
    )

    # --------------------------------------------------------
    # 3.6 Prepare prediction response
    # --------------------------------------------------------

    result = {

        "churn_probability": churn_probability,

        "churn_prediction": churn_prediction,

        "model_version": model_artifact["model_version"]
    }

    return result