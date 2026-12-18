import logging

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.database.connection import get_db
from app.schemas.customer import CustomerInput, PredictionResponse
from app.services.prediction_service import predict_and_store


logger = logging.getLogger(__name__)

router = APIRouter(tags=["Predictions"])


@router.post(
    "/predict",
    response_model=PredictionResponse,
    status_code=status.HTTP_200_OK
)
def predict_customer(
    customer: CustomerInput,
    db: Session = Depends(get_db)
):
    """
    Generate a churn prediction and save it to prediction history.
    """

    try:
        # Convert the validated Pydantic model into a dictionary.
        customer_data = customer.model_dump()

        # Generate prediction and store it in the database.
        result = predict_and_store(
            db=db,
            customer_data=customer_data
        )

        return result

    except FileNotFoundError as error:
        logger.exception("Model artifact was not found.")

        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Prediction model is not available. Please train the model first."
        ) from error

    except Exception as error:
        logger.exception("Failed to generate customer churn prediction.")

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to generate prediction due to a server error."
        ) from error