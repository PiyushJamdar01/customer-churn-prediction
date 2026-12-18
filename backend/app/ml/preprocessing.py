"""
Customer Churn Prediction
Data Cleaning and Preprocessing Module

This module contains reusable functions for:
1. Feature selection
2. Data cleaning
3. Category normalization
4. Target variable encoding
5. Numerical preprocessing
6. Categorical preprocessing
"""

import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, RobustScaler


# ============================================================
# 1. DEFINE MODEL FEATURES
# ============================================================

NUMERIC_FEATURES = [
    "senior_citizen",
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "num_support_calls",
    "late_payments"
]

CATEGORICAL_FEATURES = [
    "gender",
    "contract",
    "internet_service",
    "payment_method"
]

MODEL_FEATURES = (
    NUMERIC_FEATURES + CATEGORICAL_FEATURES
)


# ============================================================
# 2. CATEGORY MAPPINGS
# ============================================================

GENDER_MAPPING = {
    "male": "Male",
    "female": "Female",
    "unknown": "Unknown"
}

INTERNET_MAPPING = {
    "dsl": "DSL",
    "fiber optic": "Fiber optic",
    "none": "None",
    "unknown": "Unknown"
}

PAYMENT_MAPPING = {
    "upi": "UPI",
    "bank transfer": "Bank transfer",
    "credit card": "Credit card",
    "cash": "Cash"
}


# ============================================================
# 3. TEXT NORMALIZATION FUNCTIONS
# ============================================================

def normalize_text(series: pd.Series) -> pd.Series:
    """
    Remove extra spaces and convert blank strings
    into missing values.
    """

    series = series.astype("string").str.strip()

    return series.mask(series.eq(""), pd.NA)


def normalize_contract(series: pd.Series) -> pd.Series:
    """
    Convert different contract spellings
    into standard labels.
    """

    values = (
        normalize_text(series)
        .str.casefold()
        .str.replace(r"[\s_-]+", " ", regex=True)
    )

    mapping = {
        "month to month": "Month-to-month",
        "monthly": "Month-to-month",
        "one year": "One year",
        "two year": "Two year"
    }

    return (
        values.map(mapping)
        .fillna(values.str.title())
        .fillna("Unknown")
    )


def normalize_category(
    series: pd.Series,
    mapping: dict
) -> pd.Series:
    """
    Standardize categorical values using
    the provided mapping.
    """

    values = normalize_text(series).str.casefold()

    return (
        values.map(mapping)
        .fillna(values.str.title())
        .fillna("Unknown")
    )


# ============================================================
# 4. CLEAN CUSTOMER FEATURES
# ============================================================

def clean_features(data: pd.DataFrame) -> pd.DataFrame:
    """
    Clean customer input features.

    This function is reusable during:
    - Model training
    - API predictions
    """

    X = data.copy()

    # Ensure all model features exist.
    # Useful when API requests contain missing columns.

    for column in MODEL_FEATURES:

        if column not in X.columns:
            X[column] = pd.NA

    # Keep only selected ML features.

    X = X[MODEL_FEATURES].copy()

    # --------------------------------------------------------
    # 4.1 Numeric conversion
    # --------------------------------------------------------

    for column in NUMERIC_FEATURES:

        X[column] = pd.to_numeric(
            X[column],
            errors="coerce"
        )

    # --------------------------------------------------------
    # 4.2 Handle invalid tenure
    # --------------------------------------------------------

    invalid_tenure = (
        (X["tenure_months"] < 0) |
        (X["tenure_months"] == 999)
    )

    X.loc[
        invalid_tenure,
        "tenure_months"
    ] = np.nan

    # --------------------------------------------------------
    # 4.3 Validate senior citizen feature
    # --------------------------------------------------------

    X.loc[
        ~X["senior_citizen"].isin([0, 1]),
        "senior_citizen"
    ] = np.nan

    # --------------------------------------------------------
    # 4.4 Validate count features
    # --------------------------------------------------------

    count_columns = [
        "num_support_calls",
        "late_payments"
    ]

    for column in count_columns:

        X.loc[
            X[column] < 0,
            column
        ] = np.nan
        
    # Handle suspicious support-call values.
    # The supplied dataset has two values of 99,
    # while all other observations are 8 or lower.
    X.loc[
        X["num_support_calls"] > 8,
        "num_support_calls"
    ] = np.nan

    # --------------------------------------------------------
    # 4.5 Normalize categorical features
    # --------------------------------------------------------

    X["gender"] = normalize_category(
        X["gender"],
        GENDER_MAPPING
    )

    X["contract"] = normalize_contract(
        X["contract"]
    )

    X["internet_service"] = normalize_category(
        X["internet_service"],
        INTERNET_MAPPING
    )

    X["payment_method"] = normalize_category(
        X["payment_method"],
        PAYMENT_MAPPING
    )

    return X


# ============================================================
# 5. CLEAN TARGET VARIABLE
# ============================================================

def clean_target(series: pd.Series) -> pd.Series:
    """
    Convert churn labels into binary values.

    No  = 0
    Yes = 1
    """

    y = (
        series.astype("string")
        .str.strip()
        .str.casefold()
        .map({
            "yes": 1,
            "y": 1,
            "no": 0,
            "n": 0
        })
    )

    if y.isna().any():

        invalid_values = (
            series[y.isna()]
            .unique()
            .tolist()
        )

        raise ValueError(
            f"Unexpected churn labels: {invalid_values}"
        )

    return y.astype("int64")


# ============================================================
# 6. NUMERICAL PREPROCESSING PIPELINE
# ============================================================

numeric_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(
                strategy="median",
                add_indicator=True
            )
        ),

        (
            "scaler",
            RobustScaler()
        )
    ]
)


# ============================================================
# 7. CATEGORICAL PREPROCESSING PIPELINE
# ============================================================

categorical_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(
                strategy="constant",
                fill_value="Unknown"
            )
        ),

        (
            "onehot",
            OneHotEncoder(
                handle_unknown="ignore"
            )
        )
    ]
)


# ============================================================
# 8. COMBINE BOTH PREPROCESSING PIPELINES
# ============================================================

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            numeric_pipeline,
            NUMERIC_FEATURES
        ),

        (
            "categorical",
            categorical_pipeline,
            CATEGORICAL_FEATURES
        )
    ],

    remainder="drop"
)