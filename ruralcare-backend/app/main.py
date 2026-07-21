"""
FastAPI application entrypoint for the RuralCare AI backend.

Run locally with:
    uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
"""
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.v1.router import api_router
from app.core.config import settings
from app.core.logging_config import get_logger, setup_logging
from app.db.init_db import init_db
from app.ml.model_loader import get_model_bundle
from app.utils.error_handlers import register_exception_handlers

setup_logging(settings.ENVIRONMENT)
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting %s (%s environment)", settings.PROJECT_NAME, settings.ENVIRONMENT)
    init_db()
    try:
        get_model_bundle()
        logger.info("ML model bundle preloaded successfully.")
    except Exception:
        logger.exception(
            "Could not preload the ML model bundle — /api/v1/ml endpoints will fail until this is fixed."
        )
    logger.info("Startup complete.")
    yield
    logger.info("Shutting down %s", settings.PROJECT_NAME)


app = FastAPI(
    title=settings.PROJECT_NAME,
    description=(
        "Backend API for RuralCare AI — patient intake, offline-first AI triage "
        "assessment (rule-engine + ML hybrid), and analytics for rural health workers."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

if settings.BACKEND_CORS_ORIGINS:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[str(origin) for origin in settings.BACKEND_CORS_ORIGINS],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

register_exception_handlers(app)

app.include_router(api_router, prefix=settings.API_V1_PREFIX)


@app.get("/", tags=["Health"])
def root():
    return {"service": settings.PROJECT_NAME, "status": "ok", "docs": "/docs"}


@app.get("/health", tags=["Health"])
def health_check():
    return {"status": "healthy"}
