import logging

from fastapi import APIRouter, HTTPException, status

from app.ml.predict import load_model_artifact
from app.ml.preprocessing import MODEL_FEATURES


logger = logging.getLogger(__name__)

router = APIRouter(tags=["Model Information"])


@router.get("/model/info")
def get_model_info():
    """
    Return information about the currently trained model.
    """

    try:
        # Load the saved model artifact.
        artifact = load_model_artifact()

        model = artifact["model"]

        # Collect model information.
        model_type = artifact.get(
            "model_type",
            model.__class__.__name__
        )

        model_version = artifact.get("model_version")

        training_date = (
            artifact.get("training_date")
            or artifact.get("trained_at")
        )

        features_used = (
            artifact.get("features_used")
            or MODEL_FEATURES
        )

        validation_metrics = (
            artifact.get("validation_metrics")
            or artifact.get("metrics")
            or {}
        )

        return {
            "model_type": model_type,
            "model_version": model_version,
            "training_date": training_date,
            "features_used": features_used,
            "validation_metrics": validation_metrics
        }

    except FileNotFoundError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model artifact not found. Please train the model first."
        ) from error

    except Exception as error:
        logger.exception("Failed to retrieve model information.")

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to retrieve model information."
        ) from error