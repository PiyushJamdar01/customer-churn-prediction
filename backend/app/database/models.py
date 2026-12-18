"""
Customer Churn Prediction
Database Models Module

Responsibilities:
1. Define prediction history table.
2. Store customer input information.
3. Store churn prediction results.
4. Store model version and prediction timestamp.
"""

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (
    Integer,
    String,
    Float,
    DateTime,
    JSON
)

from sqlalchemy.orm import Mapped, mapped_column

from app.database.connection import Base


# ============================================================
# 1. PREDICTION HISTORY TABLE
# ============================================================

class PredictionHistory(Base):

    __tablename__ = "prediction_history"

    # --------------------------------------------------------
    # 1.1 Primary key
    # --------------------------------------------------------

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
        index=True
    )

    # --------------------------------------------------------
    # 1.2 Customer information
    # --------------------------------------------------------

    customer_id: Mapped[str | None] = mapped_column(
        String(100),
        nullable=True,
        index=True
    )

    # Store complete customer input as JSON.
    input_data: Mapped[dict[str, Any]] = mapped_column(
        JSON,
        nullable=False
    )

    # --------------------------------------------------------
    # 1.3 Prediction results
    # --------------------------------------------------------

    churn_probability: Mapped[float] = mapped_column(
        Float,
        nullable=False
    )

    churn_prediction: Mapped[str] = mapped_column(
        String(3),
        nullable=False
    )

    # --------------------------------------------------------
    # 1.4 Model information
    # --------------------------------------------------------

    model_version: Mapped[str] = mapped_column(
        String(100),
        nullable=False
    )

    # --------------------------------------------------------
    # 1.5 Prediction timestamp
    # --------------------------------------------------------

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
        index=True
    )
    