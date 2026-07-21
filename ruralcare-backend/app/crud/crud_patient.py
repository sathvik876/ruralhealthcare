from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models.patient import Patient, TriageLevel
from app.schemas.patient import PatientCreate, PatientUpdate


def create_patient(db: Session, patient_in: PatientCreate, created_by_id: int | None) -> Patient:
    patient = Patient(
        name=patient_in.name,
        age=patient_in.age,
        gender=patient_in.gender,
        village=patient_in.village,
        phone=patient_in.phone,
        abha_id=patient_in.abha_id,
        condition=patient_in.condition,
        current_triage=TriageLevel.STABLE,
        created_by_id=created_by_id,
        display_id="TEMP",
    )
    db.add(patient)
    db.flush()  # assign patient.id without committing
    patient.display_id = f"P-{1000 + patient.id}"
    db.commit()
    db.refresh(patient)
    return patient


def get_patient(db: Session, patient_id: int) -> Patient | None:
    return db.get(Patient, patient_id)


def get_patient_by_display_id(db: Session, display_id: str) -> Patient | None:
    stmt = select(Patient).where(Patient.display_id == display_id)
    return db.execute(stmt).scalar_one_or_none()


def list_patients(
    db: Session,
    skip: int = 0,
    limit: int = 20,
    village: str | None = None,
    triage: TriageLevel | None = None,
    search: str | None = None,
) -> tuple[list[Patient], int]:
    stmt = select(Patient)
    count_stmt = select(func.count()).select_from(Patient)

    if village:
        stmt = stmt.where(Patient.village.ilike(f"%{village}%"))
        count_stmt = count_stmt.where(Patient.village.ilike(f"%{village}%"))
    if triage:
        stmt = stmt.where(Patient.current_triage == triage)
        count_stmt = count_stmt.where(Patient.current_triage == triage)
    if search:
        like = f"%{search}%"
        stmt = stmt.where(Patient.name.ilike(like) | Patient.display_id.ilike(like))
        count_stmt = count_stmt.where(Patient.name.ilike(like) | Patient.display_id.ilike(like))

    total = db.execute(count_stmt).scalar_one()
    stmt = stmt.order_by(Patient.created_at.desc()).offset(skip).limit(limit)
    items = list(db.execute(stmt).scalars().all())
    return items, total


def update_patient(db: Session, patient: Patient, patient_in: PatientUpdate) -> Patient:
    update_data = patient_in.model_dump(exclude_unset=True)
    for field, value in update_data.items():
        setattr(patient, field, value)
    db.add(patient)
    db.commit()
    db.refresh(patient)
    return patient


def delete_patient(db: Session, patient: Patient) -> None:
    db.delete(patient)
    db.commit()
