
import logging
from datetime import datetime, timezone

from fastapi import APIRouter

from app.services.prediction_service import get_model_artifact


logger = logging.getLogger(__name__)

router = APIRouter(tags=["Health"])


@router.get("/health")
def health_check():
    """
    Check API status and ML model availability.
    """

    model_loaded = False
    model_version = None

    try:
        # Get the trained model artifact.
        # This loads the model if it is not already cached.
        artifact = get_model_artifact()

        model_loaded = artifact is not None

        if model_loaded:
            model_version = artifact.get("model_version")

    except FileNotFoundError:
        logger.warning(
            "Model artifact not found. Train the model first."
        )

    except Exception:
        logger.exception(
            "Unable to load the prediction model."
        )

    return {
        "status": "healthy",
        "service": "Customer Churn Prediction API",
        "model_loaded": model_loaded,
        "model_version": model_version,
        "timestamp": datetime.now(timezone.utc).isoformat()
    }
