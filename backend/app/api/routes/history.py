import logging

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.database.connection import get_db
from app.database.models import PredictionHistory


logger = logging.getLogger(__name__)

router = APIRouter(tags=["Prediction History"])


@router.get("/predictions")
def get_prediction_history(
    limit: int = Query(default=10, ge=1, le=100),
    db: Session = Depends(get_db)
):
    """
    Retrieve the most recent customer churn predictions.
    """

    try:
        # Fetch the latest prediction records from the database.
        records = (
            db.query(PredictionHistory)
            .order_by(
                PredictionHistory.created_at.desc(),
                PredictionHistory.id.desc()
            )
            .limit(limit)
            .all()
        )

        # Convert database records into API response dictionaries.
        predictions = []

        for record in records:
            predictions.append({
                "id": record.id,
                "customer_id": record.customer_id,
                "input_data": record.input_data,
                "churn_probability": record.churn_probability,
                "churn_prediction": record.churn_prediction,
                "model_version": record.model_version,
                "created_at": record.created_at
            })

        return {
            "total_records": len(predictions),
            "predictions": predictions
        }

    except Exception as error:
        logger.exception("Failed to retrieve prediction history.")

        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve prediction history."
        ) from error