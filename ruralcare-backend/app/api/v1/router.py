from fastapi import APIRouter

from app.api.v1.endpoints import analytics, auth, ml_predictions, patients, predictions, users

api_router = APIRouter()

api_router.include_router(auth.router)
api_router.include_router(users.router)
api_router.include_router(patients.router)
api_router.include_router(predictions.router)
api_router.include_router(ml_predictions.router)
api_router.include_router(analytics.router)
