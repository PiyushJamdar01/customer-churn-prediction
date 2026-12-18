"""
Customer Churn Prediction
Application Configuration

Responsibilities:
1. Manage application settings.
2. Read environment variables.
3. Configure database location.
4. Configure model artifact location.
5. Configure training dataset location.
"""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


# ============================================================
# 1. DEFINE PROJECT DIRECTORIES
# ============================================================

# Find the backend directory automatically.
BACKEND_DIR = Path(__file__).resolve().parents[2]

# Define important directories.
DATA_DIR = BACKEND_DIR / "data"

ARTIFACTS_DIR = BACKEND_DIR / "artifacts"


# ============================================================
# 2. APPLICATION SETTINGS
# ============================================================

class Settings(BaseSettings):
    """
    Central configuration class.

    Values can be overridden using environment variables
    or the backend/.env file.
    """

    # Application information.
    app_name: str = "Customer Churn Prediction API"

    debug: bool = False

    # Database configuration.
    database_url: str = (
        f"sqlite:///{(BACKEND_DIR / 'churn.db').as_posix()}"
    )

    # Machine learning configuration.
    model_artifact_path: Path = (
        ARTIFACTS_DIR / "churn_model.joblib"
    )

    training_data_path: Path = (
        DATA_DIR / "churn_train.csv"
    )

    # Prediction classification threshold.
    prediction_threshold: float = 0.50
    
    backend_cors_origins: list[str] = [
    "http://localhost:5173",
    "http://127.0.0.1:5173"
    ]

    # Read configuration from environment variables.
    model_config = SettingsConfigDict(
        env_file=BACKEND_DIR / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore"
    )


# ============================================================
# 3. CREATE SETTINGS INSTANCE
# ============================================================

settings = Settings()