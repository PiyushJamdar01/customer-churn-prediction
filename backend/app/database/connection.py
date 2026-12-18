"""
Customer Churn Prediction
Database Connection Module

Responsibilities:
1. Configure SQLAlchemy database engine.
2. Create database sessions.
3. Provide database dependency for FastAPI.
4. Initialize database tables.
"""

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from app.core.config import settings


# ============================================================
# 1. DATABASE CONFIGURATION
# ============================================================

DATABASE_URL = settings.database_url


# SQLite requires this setting when used with FastAPI.
# It allows database connections across request threads.

connect_args = {}

if DATABASE_URL.startswith("sqlite"):
    connect_args = {
        "check_same_thread": False
    }


# ============================================================
# 2. CREATE DATABASE ENGINE
# ============================================================

engine = create_engine(
    DATABASE_URL,
    connect_args=connect_args,
    echo=settings.debug
)


# ============================================================
# 3. CREATE DATABASE SESSION
# ============================================================

SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine
)


# ============================================================
# 4. DECLARE BASE CLASS
# ============================================================

class Base(DeclarativeBase):
    """
    Base class for all SQLAlchemy database models.
    """
    pass


# ============================================================
# 5. DATABASE DEPENDENCY
# ============================================================

def get_db():
    """
    Provide a database session to FastAPI endpoints.

    The session is automatically closed after
    the request is completed.
    """

    db = SessionLocal()

    try:
        yield db

    finally:
        db.close()


# ============================================================
# 6. INITIALIZE DATABASE TABLES
# ============================================================

def init_db():
    """
    Create all database tables defined in models.py.
    """

    # Import models so SQLAlchemy registers their tables.
    from app.database import models  # noqa: F401

    Base.metadata.create_all(
        bind=engine
    )

    print("Database tables initialized successfully!")
    