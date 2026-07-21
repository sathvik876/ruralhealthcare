import json

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.ml.inference import MLPredictionResult
from app.models.ml_prediction import MLPrediction
from app.schemas.ml_prediction import MLPredictionRequest


def create_ml_prediction(
    db: Session,
    request_in: MLPredictionRequest,
    result: MLPredictionResult,
    reason: str,
    first_aid: str,
    referral_advice: str,
    created_by_id: int | None,
) -> MLPrediction:
    record = MLPrediction(
        patient_id=request_in.patient_id,
        age=request_in.age,
        gender=request_in.gender.value,
        symptoms=",".join(request_in.symptoms) if request_in.symptoms else None,
        temperature_c=request_in.temperature_c,
        bp_systolic=request_in.blood_pressure.systolic,
        bp_diastolic=request_in.blood_pressure.diastolic,
        heart_rate_bpm=request_in.heart_rate_bpm,
        medical_history=",".join(request_in.medical_history) if request_in.medical_history else None,
        pain_level=request_in.pain_level,
        risk_level=result.risk_level,
        confidence=result.confidence,
        reason=reason,
        first_aid=first_aid,
        referral_advice=referral_advice,
        probabilities_json=json.dumps(result.probabilities),
        model_agreement=result.model_agreement,
        decision_tree_risk_level=result.decision_tree_risk_level,
        decision_tree_confidence=result.decision_tree_confidence,
        random_forest_risk_level=result.random_forest_risk_level,
        random_forest_confidence=result.random_forest_confidence,
        created_by_id=created_by_id,
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


def get_ml_prediction(db: Session, prediction_id: int) -> MLPrediction | None:
    return db.get(MLPrediction, prediction_id)


def list_ml_predictions(
    db: Session,
    skip: int = 0,
    limit: int = 20,
    patient_id: int | None = None,
) -> tuple[list[MLPrediction], int]:
    stmt = select(MLPrediction)
    count_stmt = select(func.count()).select_from(MLPrediction)

    if patient_id is not None:
        stmt = stmt.where(MLPrediction.patient_id == patient_id)
        count_stmt = count_stmt.where(MLPrediction.patient_id == patient_id)

    total = db.execute(count_stmt).scalar_one()
    stmt = stmt.order_by(MLPrediction.created_at.desc()).offset(skip).limit(limit)
    items = list(db.execute(stmt).scalars().all())
    return items, total


def to_response_dict(record: MLPrediction) -> dict:
    """Maps the ORM row (which stores probabilities as a JSON string) into
    the plain dict shape MLPredictionResponse expects."""
    return {
        "id": record.id,
        "patient_id": record.patient_id,
        "risk_level": record.risk_level,
        "confidence": record.confidence,
        "reason": record.reason,
        "first_aid": record.first_aid,
        "referral_advice": record.referral_advice,
        "probabilities": json.loads(record.probabilities_json),
        "model_agreement": record.model_agreement,
        "decision_tree_risk_level": record.decision_tree_risk_level,
        "decision_tree_confidence": record.decision_tree_confidence,
        "random_forest_risk_level": record.random_forest_risk_level,
        "random_forest_confidence": record.random_forest_confidence,
        "created_at": record.created_at,
    }
