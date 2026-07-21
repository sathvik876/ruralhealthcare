from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, get_db
from app.core.config import settings
from app.core.logging_config import get_logger
from app.crud.crud_patient import get_patient
from app.crud.crud_prediction import apply_clinical_override, create_prediction, get_prediction, list_predictions
from app.models.patient import TriageLevel
from app.models.prediction import Prediction
from app.models.user import User
from app.schemas.prediction import (
    ClinicalOverrideRequest,
    PredictionListResponse,
    PredictionOut,
    PredictionRequest,
)
from app.services import triage_engine
from app.utils.exceptions import NotFoundError

router = APIRouter(prefix="/predictions", tags=["AI Predictions"])
logger = get_logger(__name__)


@router.post("/assess", response_model=PredictionOut, status_code=201)
def run_assessment(
    request_in: PredictionRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """
    Run the hybrid rule-engine + ML triage assessment for a patient's
    vitals and symptoms, persist the result, and update the patient's
    current triage level.
    """
    patient = get_patient(db, request_in.patient_id)
    if not patient:
        raise NotFoundError("Patient not found.")

    result = triage_engine.assess(
        temperature_c=request_in.temperature_c,
        pulse_bpm=request_in.pulse_bpm,
        spo2_pct=request_in.spo2_pct,
        symptoms_text=request_in.symptoms_text,
        symptom_tags=request_in.symptom_tags,
    )

    prediction = Prediction(
        patient_id=patient.id,
        temperature_c=request_in.temperature_c,
        pulse_bpm=request_in.pulse_bpm,
        spo2_pct=request_in.spo2_pct,
        symptoms_text=request_in.symptoms_text,
        symptom_tags=",".join(request_in.symptom_tags) if request_in.symptom_tags else None,
        ml_confidence=result.ml_confidence,
        ml_class=result.ml_class,
        rule_override_triggered=result.rule_override_triggered,
        rule_override_reason=result.rule_override_reason,
        final_triage=result.final_triage,
        recommended_action=result.recommended_action,
        model_version=result.model_version,
        created_by_id=current_user.id,
    )
    prediction = create_prediction(db, prediction)

    patient.current_triage = TriageLevel(result.final_triage)
    db.add(patient)
    db.commit()

    logger.info(
        "Assessment run for patient %s: final_triage=%s rule_override=%s by user %s",
        patient.display_id,
        result.final_triage,
        result.rule_override_triggered,
        current_user.email,
    )
    return prediction


@router.get("", response_model=PredictionListResponse)
def get_predictions(
    page: int = Query(1, ge=1),
    page_size: int = Query(settings.DEFAULT_PAGE_SIZE, ge=1, le=settings.MAX_PAGE_SIZE),
    patient_id: int | None = Query(default=None),
    db: Session = Depends(get_db),
    _current_user: User = Depends(get_current_user),
):
    skip = (page - 1) * page_size
    items, total = list_predictions(db, skip=skip, limit=page_size, patient_id=patient_id)
    return PredictionListResponse(total=total, page=page, page_size=page_size, items=items)


@router.get("/{prediction_id}", response_model=PredictionOut)
def get_prediction_detail(
    prediction_id: int, db: Session = Depends(get_db), _current_user: User = Depends(get_current_user)
):
    prediction = get_prediction(db, prediction_id)
    if not prediction:
        raise NotFoundError("Prediction not found.")
    return prediction


@router.post("/{prediction_id}/override", response_model=PredictionOut)
def log_clinical_override(
    prediction_id: int,
    override_in: ClinicalOverrideRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """
    Let a clinician log disagreement with the AI's recommendation
    ("I disagree with this — log a clinical override" in the UI).
    Updates the linked patient's current triage to the clinician's judgement.
    """
    prediction = get_prediction(db, prediction_id)
    if not prediction:
        raise NotFoundError("Prediction not found.")

    prediction = apply_clinical_override(db, prediction, override_in)

    patient = get_patient(db, prediction.patient_id)
    if patient:
        patient.current_triage = override_in.override_triage
        db.add(patient)
        db.commit()

    logger.info(
        "Clinical override logged on prediction %s -> %s by user %s",
        prediction_id,
        override_in.override_triage.value,
        current_user.email,
    )
    return prediction
