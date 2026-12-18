
"""
Customer Churn Prediction
Model Training Module

Responsibilities:
1. Load the training dataset or receive a DataFrame.
2. Clean customer data.
3. Split training and validation data.
4. Train Logistic Regression and Random Forest.
5. Evaluate both models.
6. Select the best model.
7. Save the complete trained pipeline.
"""

from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import joblib

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    roc_auc_score
)

from app.ml.preprocessing import (
    MODEL_FEATURES,
    clean_features,
    clean_target,
    preprocessor
)


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

RANDOM_STATE = 42
TEST_SIZE = 0.20

# Find the backend directory automatically.
BACKEND_DIR = Path(__file__).resolve().parents[2]

# Dataset location.
DATA_PATH = BACKEND_DIR / "data" / "churn_train.csv"

# Model artifact location.
ARTIFACT_PATH = (
    BACKEND_DIR / "artifacts" / "churn_model.joblib"
)


# ============================================================
# 2. EVALUATION FUNCTIONS
# ============================================================

def precision_at_k(y_true, y_prob, fraction=0.20):
    """
    Calculate Precision@20%.

    Select customers with the highest churn probabilities
    and calculate how many actually churned.
    """

    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)

    # Number of customers to select.
    k = max(
        1,
        int(np.ceil(len(y_true) * fraction))
    )

    # Get indices of customers with highest risk.
    top_indices = np.argsort(
        -y_prob,
        kind="stable"
    )[:k]

    # Actual churners among selected customers.
    actual_churners = y_true[top_indices].sum()

    return float(actual_churners / k)


def recall_at_k(y_true, y_prob, fraction=0.20):
    """
    Calculate Recall@20%.

    Calculate how many actual churners are captured
    within the selected top-risk customers.
    """

    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)

    # Number of customers to select.
    k = max(
        1,
        int(np.ceil(len(y_true) * fraction))
    )

    # Select highest-risk customers.
    top_indices = np.argsort(
        -y_prob,
        kind="stable"
    )[:k]

    actual_churners = y_true[top_indices].sum()

    total_churners = y_true.sum()

    if total_churners == 0:
        return 0.0

    return float(actual_churners / total_churners)


def evaluate_model(model, X_valid, y_valid):
    """
    Evaluate a trained model using validation data.
    """

    # Predict customer classes.
    predictions = model.predict(X_valid)

    # Predict churn probabilities.
    probabilities = model.predict_proba(X_valid)[:, 1]

    # Calculate evaluation metrics.
    metrics = {
        "accuracy": float(
            accuracy_score(y_valid, predictions)
        ),

        "roc_auc": float(
            roc_auc_score(y_valid, probabilities)
        ),

        "precision_at_20pct": precision_at_k(
            y_valid,
            probabilities
        ),

        "recall_at_20pct": recall_at_k(
            y_valid,
            probabilities
        )
    }

    return metrics


# ============================================================
# 3. MAIN TRAINING FUNCTION
# ============================================================

def train_and_save_model(
    csv_path=DATA_PATH,
    artifact_path=ARTIFACT_PATH,
    dataframe=None
):
    """
    Train two models, select the best model
    and save the final trained pipeline.

    Accepts either:
    1. A CSV file path.
    2. An existing Pandas DataFrame.

    The DataFrame option is used by the FastAPI
    training endpoint.
    """

    csv_path = Path(csv_path)
    artifact_path = Path(artifact_path)

    # --------------------------------------------------------
    # 3.1 Load dataset
    # --------------------------------------------------------

    if dataframe is None:

        if not csv_path.exists():
            raise FileNotFoundError(
                f"Training dataset not found: {csv_path}"
            )

        df = pd.read_csv(csv_path)

    else:

        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError(
                "Training data must be a pandas DataFrame."
            )

        df = dataframe.copy()

    if df.empty:
        raise ValueError("Training dataset is empty.")

    if "churned" not in df.columns:
        raise ValueError(
            "Training dataset must contain 'churned' column."
        )

    print("\n========== DATASET INFORMATION ==========")

    print("Original records:", len(df))

    # --------------------------------------------------------
    # 3.2 Remove duplicate records
    # --------------------------------------------------------

    duplicate_count = df.duplicated().sum()

    df = df.drop_duplicates().copy()

    print("Duplicate records removed:", duplicate_count)
    print("Records after cleaning:", len(df))

    # --------------------------------------------------------
    # 3.3 Clean features and target
    # --------------------------------------------------------

    X = clean_features(df)

    y = clean_target(df["churned"])

    # Check whether both target classes are available.
    if y.nunique() != 2:
        raise ValueError(
            "Training data must contain both churn classes."
        )

    print("\nSelected features:", len(MODEL_FEATURES))
    print("Churned customers:", int(y.sum()))
    print("Not churned customers:", int((y == 0).sum()))

    # --------------------------------------------------------
    # 3.4 Split training and validation data
    # --------------------------------------------------------

    X_train, X_valid, y_train, y_valid = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print("\n========== DATA SPLIT ==========")

    print("Training records:", len(X_train))
    print("Validation records:", len(X_valid))

    # --------------------------------------------------------
    # 3.5 Define machine learning models
    # --------------------------------------------------------

    # Use independent copies of the preprocessing
    # transformer for each model.

    models = {

        "Logistic Regression": Pipeline(
            steps=[
                (
                    "preprocessor",
                    clone(preprocessor)
                ),

                (
                    "classifier",
                    LogisticRegression(
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE
                    )
                )
            ]
        ),

        "Random Forest": Pipeline(
            steps=[
                (
                    "preprocessor",
                    clone(preprocessor)
                ),

                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=300,
                        min_samples_leaf=2,
                        class_weight="balanced_subsample",
                        random_state=RANDOM_STATE,
                        n_jobs=-1
                    )
                )
            ]
        )
    }

    # --------------------------------------------------------
    # 3.6 Train and evaluate both models
    # --------------------------------------------------------

    model_results = {}
    comparison_results = []

    print("\n========== MODEL TRAINING ==========")

    for model_name, model in models.items():

        print(f"\nTraining {model_name}...")

        # Train model using training dataset.
        model.fit(X_train, y_train)

        print(f"{model_name} training completed!")

        # Evaluate using validation dataset.
        metrics = evaluate_model(
            model,
            X_valid,
            y_valid
        )

        model_results[model_name] = metrics

        comparison_results.append({
            "Model": model_name,
            **metrics
        })

    # --------------------------------------------------------
    # 3.7 Compare models
    # --------------------------------------------------------

    results_df = pd.DataFrame(comparison_results)

    print("\n========== MODEL COMPARISON ==========")

    print(
        results_df.to_string(index=False)
    )

    # --------------------------------------------------------
    # 3.8 Select the best model
    # --------------------------------------------------------

    # Precision@20% is our primary business metric.
    # ROC-AUC and Recall@20% are tie-breakers.

    best_model_name = max(
        model_results,
        key=lambda name: (
            model_results[name]["precision_at_20pct"],
            model_results[name]["roc_auc"],
            model_results[name]["recall_at_20pct"]
        )
    )

    best_metrics = model_results[best_model_name]

    print("\n========== BEST MODEL ==========")

    print("Selected model:", best_model_name)

    print(
        "Precision@20%:",
        round(best_metrics["precision_at_20pct"], 4)
    )

    print(
        "ROC-AUC:",
        round(best_metrics["roc_auc"], 4)
    )

    # --------------------------------------------------------
    # 3.9 Retrain selected model on complete dataset
    # --------------------------------------------------------

    print("\nRetraining selected model on all records...")

    final_model = clone(models[best_model_name])

    final_model.fit(X, y)

    print("Final model training completed!")

    # --------------------------------------------------------
    # 3.10 Create model metadata
    # --------------------------------------------------------

    training_date = datetime.now(
        timezone.utc
    ).isoformat()

    model_version = datetime.now(
        timezone.utc
    ).strftime("churn-%Y%m%d-%H%M%S")

    artifact = {

        "model": final_model,

        "model_type": best_model_name,

        "model_version": model_version,

        "training_date": training_date,

        "features_used": MODEL_FEATURES,

        "validation_metrics": best_metrics,

        "comparison_metrics": model_results,

        "training_rows": int(len(X)),

        "validation_rows": int(len(X_valid))
    }

    # --------------------------------------------------------
    # 3.11 Save trained model
    # --------------------------------------------------------

    artifact_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(
        artifact,
        artifact_path
    )

    print("\n========== MODEL SAVED ==========")

    print("Model location:", artifact_path)

    print("Model version:", model_version)

    print("\nTraining process completed successfully!")

    # Return information for API integration.
    return {
        "status": "trained",
        "model_type": best_model_name,
        "model_version": model_version,
        "metrics": best_metrics,
        "rows_used": int(len(X))
    }


# ============================================================
# 4. DATAFRAME TRAINING FUNCTION FOR FASTAPI
# ============================================================

def train_model_from_dataframe(df: pd.DataFrame):
    """
    Train and save a churn model using an existing DataFrame.

    This function is called by the FastAPI /train endpoint.
    """

    return train_and_save_model(
        dataframe=df
    )


# ============================================================
# 5. RUN TRAINING SCRIPT DIRECTLY
# ============================================================

if __name__ == "__main__":

    result = train_and_save_model()

    print("\nFinal Training Result:")

    print(result)
