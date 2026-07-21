from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, get_db
from app.core.config import settings
from app.core.logging_config import get_logger
from app.crud.crud_patient import (
    create_patient,
    delete_patient,
    get_patient,
    list_patients,
    update_patient,
)
from app.crud.crud_prediction import list_predictions
from app.models.patient import TriageLevel
from app.models.user import User
from app.schemas.patient import PatientCreate, PatientListResponse, PatientOut, PatientUpdate
from app.schemas.prediction import PredictionOut
from app.utils.exceptions import NotFoundError

router = APIRouter(prefix="/patients", tags=["Patients"])
logger = get_logger(__name__)


@router.post("", response_model=PatientOut, status_code=201)
def create_new_patient(
    patient_in: PatientCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Register a new patient intake record."""
    patient = create_patient(db, patient_in, created_by_id=current_user.id)
    logger.info("Patient created: %s by user %s", patient.display_id, current_user.email)
    return patient


@router.get("", response_model=PatientListResponse)
def get_patients(
    page: int = Query(1, ge=1),
    page_size: int = Query(settings.DEFAULT_PAGE_SIZE, ge=1, le=settings.MAX_PAGE_SIZE),
    village: str | None = Query(default=None, description="Filter by village name (partial match)"),
    triage: TriageLevel | None = Query(default=None, description="Filter by current triage level"),
    search: str | None = Query(default=None, description="Search by patient name or display ID"),
    db: Session = Depends(get_db),
    _current_user: User = Depends(get_current_user),
):
    """List patients with pagination and optional filters."""
    skip = (page - 1) * page_size
    items, total = list_patients(db, skip=skip, limit=page_size, village=village, triage=triage, search=search)
    return PatientListResponse(total=total, page=page, page_size=page_size, items=items)


@router.get("/{patient_id}", response_model=PatientOut)
def get_patient_detail(
    patient_id: int, db: Session = Depends(get_db), _current_user: User = Depends(get_current_user)
):
    patient = get_patient(db, patient_id)
    if not patient:
        raise NotFoundError("Patient not found.")
    return patient


@router.put("/{patient_id}", response_model=PatientOut)
def update_patient_detail(
    patient_id: int,
    patient_in: PatientUpdate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    patient = get_patient(db, patient_id)
    if not patient:
        raise NotFoundError("Patient not found.")
    updated = update_patient(db, patient, patient_in)
    logger.info("Patient updated: %s by user %s", updated.display_id, current_user.email)
    return updated


@router.delete("/{patient_id}", status_code=204)
def delete_patient_record(
    patient_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    patient = get_patient(db, patient_id)
    if not patient:
        raise NotFoundError("Patient not found.")
    delete_patient(db, patient)
    logger.info("Patient deleted: %s by user %s", patient.display_id, current_user.email)
    return None


@router.get("/{patient_id}/history", response_model=list[PredictionOut])
def get_patient_history(
    patient_id: int,
    db: Session = Depends(get_db),
    _current_user: User = Depends(get_current_user),
):
    """Full AI assessment / prediction history for a single patient, most recent first."""
    patient = get_patient(db, patient_id)
    if not patient:
        raise NotFoundError("Patient not found.")
    items, _total = list_predictions(db, skip=0, limit=1000, patient_id=patient_id)
    return items
