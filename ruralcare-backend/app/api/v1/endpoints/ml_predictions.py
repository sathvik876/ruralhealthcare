from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, get_db
from app.core.config import settings
from app.core.logging_config import get_logger
from app.crud.crud_ml_prediction import (
    create_ml_prediction,
    get_ml_prediction,
    list_ml_predictions,
    to_response_dict,
)
from app.ml import clinical_advisor
from app.ml.inference import predict_risk
from app.ml.model_loader import get_model_bundle
from app.models.user import User
from app.schemas.ml_prediction import MLPredictionListResponse, MLPredictionRequest, MLPredictionResponse
from app.utils.exceptions import NotFoundError

router = APIRouter(prefix="/ml", tags=["ML Risk Prediction"])
logger = get_logger(__name__)


@router.get("/health")
def ml_health_check(_current_user: User = Depends(get_current_user)):
    """Confirms the trained model is loaded and reports its metadata."""
    bundle = get_model_bundle()
    return {
        "status": "loaded",
        "class_labels": bundle["class_labels"],
        "feature_count": len(bundle["feature_columns"]),
        "ensemble_weights": bundle["ensemble_weights"],
    }


@router.post("/predict", response_model=MLPredictionResponse, status_code=201)
def predict(
    request_in: MLPredictionRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """
    Runs the trained Decision Tree + Random Forest ensemble on a patient's
    vitals, symptoms, and medical history, and returns a risk level with
    confidence, a plain-language reason, first-aid guidance, and referral
    advice. The result is persisted for audit/history purposes.
    """
    result = predict_risk(
        age=request_in.age,
        gender=request_in.gender.value,
        temperature_c=request_in.temperature_c,
        pulse_bpm=request_in.heart_rate_bpm,
        spo2_pct=request_in.spo2_pct,
        bp_systolic=request_in.blood_pressure.systolic,
        bp_diastolic=request_in.blood_pressure.diastolic,
        pain_level=request_in.pain_level,
        symptoms=request_in.symptoms,
        medical_history=request_in.medical_history,
    )

    reason = clinical_advisor.build_reason(
        risk_level=result.risk_level,
        confidence=result.confidence,
        model_agreement=result.model_agreement,
        engineered_features=result.engineered_features,
        symptoms=request_in.symptoms,
        medical_history=request_in.medical_history,
        pain_level=request_in.pain_level,
    )
    first_aid = clinical_advisor.build_first_aid(
        risk_level=result.risk_level,
        engineered_features=result.engineered_features,
        symptoms=request_in.symptoms,
    )
    referral_advice = clinical_advisor.build_referral_advice(
        risk_level=result.risk_level,
        medical_history=request_in.medical_history,
        engineered_features=result.engineered_features,
    )

    record = create_ml_prediction(
        db,
        request_in=request_in,
        result=result,
        reason=reason,
        first_aid=first_aid,
        referral_advice=referral_advice,
        created_by_id=current_user.id,
    )

    logger.info(
        "ML prediction: risk_level=%s confidence=%.3f agreement=%s patient_id=%s by user %s",
        result.risk_level,
        result.confidence,
        result.model_agreement,
        request_in.patient_id,
        current_user.email,
    )

    return MLPredictionResponse(**to_response_dict(record))


@router.get("/predictions", response_model=MLPredictionListResponse)
def get_predictions(
    page: int = Query(1, ge=1),
    page_size: int = Query(settings.DEFAULT_PAGE_SIZE, ge=1, le=settings.MAX_PAGE_SIZE),
    patient_id: int | None = Query(default=None),
    db: Session = Depends(get_db),
    _current_user: User = Depends(get_current_user),
):
    """Lists past ML risk assessments, most recent first."""
    skip = (page - 1) * page_size
    items, total = list_ml_predictions(db, skip=skip, limit=page_size, patient_id=patient_id)
    return MLPredictionListResponse(
        total=total,
        page=page,
        page_size=page_size,
        items=[MLPredictionResponse(**to_response_dict(r)) for r in items],
    )


@router.get("/predictions/{prediction_id}", response_model=MLPredictionResponse)
def get_prediction_detail(
    prediction_id: int,
    db: Session = Depends(get_db),
    _current_user: User = Depends(get_current_user),
):
    record = get_ml_prediction(db, prediction_id)
    if not record:
        raise NotFoundError("ML prediction record not found.")
    return MLPredictionResponse(**to_response_dict(record))
