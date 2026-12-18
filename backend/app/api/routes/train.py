from io import BytesIO

import pandas as pd
from fastapi import APIRouter, File, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool

from app.ml.train import train_model_from_dataframe
from app.services.prediction_service import reload_model_artifact


router = APIRouter(tags=["Training"])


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

    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a valid CSV file."
        )

    try:
        contents = await file.read()

        if not contents:
            raise HTTPException(
                status_code=400,
                detail="The uploaded CSV file is empty."
            )

        df = pd.read_csv(BytesIO(contents))

        missing_columns = REQUIRED_COLUMNS - set(df.columns)

        if missing_columns:
            raise HTTPException(
                status_code=422,
                detail={
                    "message": "CSV is missing required columns.",
                    "missing_columns": sorted(missing_columns)
                }
            )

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

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Model training failed: {str(error)}"
        )

    finally:
        await file.close()