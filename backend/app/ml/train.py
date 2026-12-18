
"""
Customer Churn Prediction
Model Training Module

Responsibilities:
1. Load the training dataset or receive a DataFrame.
2. Validate and clean customer data.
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

from app.core.config import settings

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

REQUIRED_TRAINING_COLUMNS = {
    "customer_id",
    "gender",
    "senior_citizen",
    "tenure_months",
    "contract",
    "internet_service",
    "monthly_charges",
    "total_charges",
    "num_support_calls",
    "late_payments",
    "payment_method",
    "retention_call_outcome",
    "churned",
}

# Read paths from application configuration.
# This avoids hardcoding project directories.
DATA_PATH = Path(settings.training_data_path).expanduser()
ARTIFACT_PATH = Path(settings.model_artifact_path).expanduser()


# ============================================================
# 2. EVALUATION FUNCTIONS
# ============================================================

def precision_at_k(y_true, y_prob, fraction=0.20):
    """
    Calculate Precision@K.

    Select the customers with the highest churn probabilities
    and calculate how many actually churned.
    """

    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)

    if len(y_true) == 0:
        raise ValueError("Cannot calculate Precision@K on empty data.")

    if len(y_true) != len(y_prob):
        raise ValueError("y_true and y_prob must have equal lengths.")

    if not 0 < fraction <= 1:
        raise ValueError("fraction must be greater than 0 and at most 1.")

    # Number of customers to select.
    k = max(
        1,
        int(np.ceil(len(y_true) * fraction))
    )

    # Get indices of customers with the highest churn probability.
    top_indices = np.argsort(
        -y_prob,
        kind="stable"
    )[:k]

    # Actual churners among selected customers.
    actual_churners = y_true[top_indices].sum()

    return float(actual_churners / k)


def recall_at_k(y_true, y_prob, fraction=0.20):
    """
    Calculate Recall@K.

    Calculate how many actual churners are captured
    within the selected top-risk customers.
    """

    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)

    if len(y_true) == 0:
        raise ValueError("Cannot calculate Recall@K on empty data.")

    if len(y_true) != len(y_prob):
        raise ValueError("y_true and y_prob must have equal lengths.")

    if not 0 < fraction <= 1:
        raise ValueError("fraction must be greater than 0 and at most 1.")

    # Number of customers to select.
    k = max(
        1,
        int(np.ceil(len(y_true) * fraction))
    )

    # Select customers with the highest churn probability.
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
    probabilities_all = model.predict_proba(X_valid)

    # Find the probability column corresponding to churn class 1.
    classes = list(model.classes_)

    if 1 not in classes:
        raise ValueError(
            "The trained model does not contain churn class 1."
        )

    churn_class_index = classes.index(1)

    probabilities = probabilities_all[:, churn_class_index]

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
# 3. DATA VALIDATION
# ============================================================

def validate_training_data(df):
    """
    Validate the training DataFrame.

    Checks:
    1. DataFrame is not empty.
    2. Required columns are available.
    3. Exact duplicate rows are removed.
    4. Customer IDs are not empty.
    5. Conflicting duplicate customer IDs are rejected.
    6. Both churn classes are present.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            "Training data must be a pandas DataFrame."
        )

    if df.empty:
        raise ValueError(
            "Training dataset is empty."
        )

    # Validate required columns.
    missing_columns = REQUIRED_TRAINING_COLUMNS - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    print("\n========== DATASET INFORMATION ==========")

    print("Original records:", len(df))

    # Remove completely duplicated records.
    original_rows = len(df)

    df = df.drop_duplicates().copy()

    duplicate_rows_removed = original_rows - len(df)

    print("Duplicate rows removed:", duplicate_rows_removed)
    print("Records after duplicate removal:", len(df))

    # Validate customer IDs.
    customer_ids = (
        df["customer_id"]
        .astype("string")
        .str.strip()
    )

    if customer_ids.isna().any() or customer_ids.eq("").any():
        raise ValueError(
            "Customer IDs cannot be empty."
        )

    # Reject conflicting records for the same customer.
    duplicate_ids = customer_ids.duplicated(keep=False)

    if duplicate_ids.any():

        invalid_ids = (
            customer_ids[duplicate_ids]
            .unique()
            .tolist()
        )

        raise ValueError(
            "Conflicting duplicate customer IDs found: "
            f"{invalid_ids}"
        )

    # Clean target labels using shared preprocessing.
    y = clean_target(df["churned"])

    # Ensure both churn classes exist.
    if set(pd.Series(y).dropna().unique()) != {0, 1}:
        raise ValueError(
            "Training data must contain both churn classes: 0 and 1."
        )

    if pd.Series(y).isna().any():
        raise ValueError(
            "Target column contains missing values after cleaning."
        )

    # Stratified splitting requires at least two records per class.
    class_counts = pd.Series(y).value_counts()

    if class_counts.min() < 2:
        raise ValueError(
            "At least two records from each churn class are required "
            "for stratified train-validation splitting."
        )

    return df, y


# ============================================================
# 4. MAIN TRAINING FUNCTION
# ============================================================

def train_and_save_model(
    csv_path=DATA_PATH,
    artifact_path=ARTIFACT_PATH,
    dataframe=None
):
    """
    Train two models, select the best model,
    and save the final trained pipeline.

    Accepts either:
    1. A CSV file path.
    2. An existing Pandas DataFrame.

    The DataFrame option is used by the FastAPI
    training endpoint.
    """

    csv_path = Path(csv_path).expanduser()
    artifact_path = Path(artifact_path).expanduser()

    # --------------------------------------------------------
    # 4.1 Load dataset
    # --------------------------------------------------------

    if dataframe is None:

        if not csv_path.exists():
            raise FileNotFoundError(
                f"Training dataset not found: {csv_path}"
            )

        print("\nLoading training dataset:", csv_path)

        df = pd.read_csv(csv_path)

    else:

        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError(
                "Training data must be a pandas DataFrame."
            )

        df = dataframe.copy()

        print("\nTraining using the supplied DataFrame.")

    # --------------------------------------------------------
    # 4.2 Validate and clean dataset
    # --------------------------------------------------------

    df, y = validate_training_data(df)

    # Prepare features using shared backend preprocessing.
    X = clean_features(df)

    if X.empty:
        raise ValueError(
            "No usable feature records remain after preprocessing."
        )

    if X.shape[1] == 0:
        raise ValueError(
            "No model features are available after preprocessing."
        )

    if len(X) != len(y):
        raise ValueError(
            "Feature and target row counts do not match."
        )

    print("\n========== CLEANED DATA INFORMATION ==========")

    print("Total records:", len(X))
    print("Selected features:", len(MODEL_FEATURES))
    print("Feature shape:", X.shape)
    print("Churned customers:", int((y == 1).sum()))
    print("Not churned customers:", int((y == 0).sum()))

    # --------------------------------------------------------
    # 4.3 Split training and validation data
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

    print(
        "Training churn distribution:\n",
        pd.Series(y_train).value_counts()
    )

    print(
        "\nValidation churn distribution:\n",
        pd.Series(y_valid).value_counts()
    )

    # --------------------------------------------------------
    # 4.4 Define machine learning models
    # --------------------------------------------------------

    # Use independent copies of the preprocessing transformer.
    # Both models receive the same preprocessing logic.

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
    # 4.5 Train and evaluate both models
    # --------------------------------------------------------

    model_results = {}
    comparison_results = []

    print("\n========== MODEL TRAINING ==========")

    for model_name, model in models.items():

        print(f"\nTraining {model_name}...")

        # Train using training data.
        model.fit(X_train, y_train)

        print(f"{model_name} training completed!")

        # Evaluate using validation data.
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
    # 4.6 Compare models
    # --------------------------------------------------------

    results_df = pd.DataFrame(comparison_results)

    print("\n========== MODEL COMPARISON ==========")

    print(
        results_df.to_string(index=False)
    )

    # --------------------------------------------------------
    # 4.7 Select the best model
    # --------------------------------------------------------

    # Precision@20% is the primary business metric.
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
        "Accuracy:",
        round(best_metrics["accuracy"], 4)
    )

    print(
        "ROC-AUC:",
        round(best_metrics["roc_auc"], 4)
    )

    print(
        "Precision@20%:",
        round(best_metrics["precision_at_20pct"], 4)
    )

    print(
        "Recall@20%:",
        round(best_metrics["recall_at_20pct"], 4)
    )

    # --------------------------------------------------------
    # 4.8 Retrain selected model on complete dataset
    # --------------------------------------------------------

    print("\nRetraining selected model on all records...")

    final_model = clone(models[best_model_name])

    final_model.fit(X, y)

    print("Final model training completed!")

    # --------------------------------------------------------
    # 4.9 Create model metadata
    # --------------------------------------------------------

    training_datetime = datetime.now(timezone.utc)

    training_date = training_datetime.isoformat()

    model_version = training_datetime.strftime(
        "churn-%Y%m%d-%H%M%S"
    )

    artifact = {
        "model": final_model,
        "model_type": best_model_name,
        "model_version": model_version,
        "training_date": training_date,
        "features_used": list(MODEL_FEATURES),
        "validation_metrics": best_metrics,
        "comparison_metrics": model_results,
        "training_rows": int(len(X)),
        "validation_rows": int(len(X_valid))
    }

    # --------------------------------------------------------
    # 4.10 Save trained model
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
    print("Model type:", best_model_name)
    print("Model version:", model_version)

    print("\nTraining process completed successfully!")

    # Return information for FastAPI integration.
    return {
        "status": "trained",
        "model_type": best_model_name,
        "model_version": model_version,
        "metrics": best_metrics,
        "rows_used": int(len(X))
    }


# ============================================================
# 5. DATAFRAME TRAINING FUNCTION FOR FASTAPI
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
# 6. RUN TRAINING SCRIPT DIRECTLY
# ============================================================

if __name__ == "__main__":

    result = train_and_save_model()

    print("\n========== FINAL TRAINING RESULT ==========")

    print(result)
