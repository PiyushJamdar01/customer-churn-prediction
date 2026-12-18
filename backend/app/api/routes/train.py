import logging
from io import BytesIO

import pandas as pd

from fastapi import APIRouter, File, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool

from app.ml.train import train_model_from_dataframe
from app.services.prediction_service import reload_model_artifact


# Configure logger.
logger = logging.getLogger(__name__)

router = APIRouter(tags=["Training"])


# Required columns for model training.
REQUIRED_COLUMNS = {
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


@router.post("/train")
async def train_endpoint(file: UploadFile = File(...)):
    """
    Upload a CSV file, train a new churn model,
    and activate the newly trained model.
    """

    # Validate uploaded file extension.
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a valid CSV file."
        )

    try:
        # Read uploaded file.
        contents = await file.read()

        if not contents:
            raise HTTPException(
                status_code=400,
                detail="The uploaded CSV file is empty."
            )

        # Convert CSV content into a DataFrame.
        df = pd.read_csv(BytesIO(contents))

        # Validate required columns.
        missing_columns = REQUIRED_COLUMNS - set(df.columns)

        if missing_columns:
            raise HTTPException(
                status_code=422,
                detail={
                    "message": "CSV is missing required columns.",
                    "missing_columns": sorted(missing_columns)
                }
            )

        # Validate dataset records.
        if df.empty:
            raise HTTPException(
                status_code=422,
                detail="The CSV file contains no customer records."
            )

        # Train the model without blocking the async event loop.
        training_result = await run_in_threadpool(
            train_model_from_dataframe,
            df
        )

        # Activate the newly saved model in the prediction service.
        artifact = reload_model_artifact()

        return {
            "status": "trained",
            "message": "Customer churn model trained successfully.",
            "model_version": artifact["model_version"],
            "metrics": training_result["metrics"],
            "rows_used": training_result["rows_used"]
        }

    except HTTPException:
        # Preserve existing HTTP error responses.
        raise

    except pd.errors.EmptyDataError:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file does not contain valid CSV data."
        )

    except pd.errors.ParserError:
        raise HTTPException(
            status_code=400,
            detail="Unable to parse the CSV file. Please check its format."
        )

    except ValueError as error:
        # Invalid training data should return HTTP 422.
        raise HTTPException(
            status_code=422,
            detail=str(error)
        ) from error

    except Exception as error:
        # Log unexpected errors for debugging.
        logger.exception("Model training failed.")

        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred during model training."
        ) from error

    finally:
        # Always close the uploaded file.
        await file.close()
