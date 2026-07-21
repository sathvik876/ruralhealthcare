from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models.prediction import Prediction
from app.schemas.prediction import ClinicalOverrideRequest


def create_prediction(db: Session, prediction: Prediction) -> Prediction:
    db.add(prediction)
    db.commit()
    db.refresh(prediction)
    return prediction


def get_prediction(db: Session, prediction_id: int) -> Prediction | None:
    return db.get(Prediction, prediction_id)


def list_predictions(
    db: Session,
    skip: int = 0,
    limit: int = 20,
    patient_id: int | None = None,
) -> tuple[list[Prediction], int]:
    stmt = select(Prediction)
    count_stmt = select(func.count()).select_from(Prediction)

    if patient_id is not None:
        stmt = stmt.where(Prediction.patient_id == patient_id)
        count_stmt = count_stmt.where(Prediction.patient_id == patient_id)

    total = db.execute(count_stmt).scalar_one()
    stmt = stmt.order_by(Prediction.created_at.desc()).offset(skip).limit(limit)
    items = list(db.execute(stmt).scalars().all())
    return items, total


def apply_clinical_override(
    db: Session, prediction: Prediction, override_in: ClinicalOverrideRequest
) -> Prediction:
    prediction.clinician_override = True
    prediction.clinician_override_triage = override_in.override_triage.value
    prediction.clinician_override_note = override_in.note
    db.add(prediction)
    db.commit()
    db.refresh(prediction)
    return prediction
