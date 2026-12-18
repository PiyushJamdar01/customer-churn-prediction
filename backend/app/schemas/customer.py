"""
Customer Churn Prediction
Request and Response Schemas

Responsibilities:
1. Validate incoming customer information.
2. Define prediction response structure.
3. Validate prediction probability and output values.
"""

from typing import Optional, Literal

from pydantic import BaseModel, ConfigDict, Field


# ============================================================
# 1. CUSTOMER INPUT SCHEMA
# ============================================================

class CustomerInput(BaseModel):
    """
    Schema for incoming customer information.

    All fields are optional because the assignment
    allows missing or null customer fields.
    """

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        allow_inf_nan=False
    )

    # Customer identification
    customer_id: Optional[str] = Field(
        default=None,
        description="Unique customer identifier"
    )

    # Demographic information
    gender: Optional[str] = None

    senior_citizen: Optional[int] = Field(
        default=None,
        description="Senior citizen indicator (0 or 1)"
    )

    # Subscription information
    tenure_months: Optional[int] = None

    contract: Optional[str] = None

    internet_service: Optional[str] = None

    # Billing information
    monthly_charges: Optional[float] = None

    total_charges: Optional[str | float | int] = None

    # Customer activity
    num_support_calls: Optional[int] = None

    late_payments: Optional[int] = None

    payment_method: Optional[str] = None

    retention_call_outcome: Optional[str] = None


# ============================================================
# 2. PREDICTION RESPONSE SCHEMA
# ============================================================

class PredictionResponse(BaseModel):
    """
    Schema for the customer churn prediction response.
    """

    churn_probability: float = Field(
        ge=0.0,
        le=1.0,
        description="Probability of customer churn"
    )

    churn_prediction: Literal["Yes", "No"]

    model_version: str