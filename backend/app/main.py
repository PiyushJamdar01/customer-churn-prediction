
"""
Customer Churn Prediction - Main Application

Purpose:
This is the main entry point of the FastAPI backend.

Responsibilities:
1. Configure application logging.
2. Initialize the SQLite database.
3. Configure CORS for React frontend communication.
4. Register all API routers.
5. Provide the root API endpoint.
"""
from fastapi.middleware.cors import CORSMiddleware
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import settings
from app.database.connection import init_db

# Import all API routers
from app.api.routes.health import router as health_router
from app.api.routes.train import router as train_router
from app.api.routes.predict import router as predict_router
from app.api.routes.history import router as history_router
from app.api.routes.model_info import router as model_info_router


# ============================================================
# 1. LOGGING CONFIGURATION
# ============================================================

logging.basicConfig(
    level=logging.DEBUG if settings.debug else logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)


# ============================================================
# 2. APPLICATION LIFESPAN
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Handle application startup and shutdown events.
    """

    # Initialize database when the backend starts.
    logger.info("Starting Customer Churn Prediction API...")

    init_db()

    logger.info("Application startup completed successfully.")

    yield

    # Execute when the backend shuts down.
    logger.info("Shutting down Customer Churn Prediction API...")


# ============================================================
# 3. CREATE FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title=settings.app_name,
    description="API for Customer Churn Prediction using Machine Learning.",
    version="1.0.0",
    debug=settings.debug,
    lifespan=lifespan
)


# ============================================================
# 4. CORS MIDDLEWARE CONFIGURATION
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.backend_cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

# ============================================================
# 5. REGISTER API ROUTERS
# ============================================================

app.include_router(health_router)
app.include_router(train_router)
app.include_router(predict_router)
app.include_router(history_router)
app.include_router(model_info_router)


# ============================================================
# 6. ROOT ENDPOINT
# ============================================================

@app.get("/", tags=["Root"])
def root():
    """
    Return basic API information.
    """

    return {
        "message": "Welcome to Customer Churn Prediction API",
        "status": "running",
        "documentation": "/docs"
    }
