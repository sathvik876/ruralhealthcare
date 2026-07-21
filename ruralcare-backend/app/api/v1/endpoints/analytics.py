from collections import Counter
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, get_db
from app.models.patient import Patient
from app.models.prediction import Prediction
from app.models.user import User
from app.schemas.analytics import SummaryStats, TriageSplitSlice, TriageTrendPoint, VillageCaseload

router = APIRouter(prefix="/analytics", tags=["Analytics"])

TRIAGE_COLORS = {"stable": "#2FAE60", "moderate": "#F5A623", "critical": "#E5484D"}


@router.get("/summary", response_model=SummaryStats)
def get_summary(db: Session = Depends(get_db), _current_user: User = Depends(get_current_user)):
    """High-level counters for the main dashboard's stat cards."""
    total_patients = db.execute(select(func.count()).select_from(Patient)).scalar_one()
    total_assessments = db.execute(select(func.count()).select_from(Prediction)).scalar_one()

    triage_counts = dict(
        db.execute(
            select(Patient.current_triage, func.count()).group_by(Patient.current_triage)
        ).all()
    )
    critical_count = triage_counts.get("critical", 0)
    moderate_count = triage_counts.get("moderate", 0)
    stable_count = triage_counts.get("stable", 0)

    overrides_logged = db.execute(
        select(func.count()).select_from(Prediction).where(Prediction.clinician_override.is_(True))
    ).scalar_one()

    villages_covered = db.execute(select(func.count(func.distinct(Patient.village)))).scalar_one()

    return SummaryStats(
        total_patients=total_patients,
        total_assessments=total_assessments,
        critical_count=critical_count,
        moderate_count=moderate_count,
        stable_count=stable_count,
        overrides_logged=overrides_logged,
        villages_covered=villages_covered,
    )


@router.get("/triage-trend", response_model=list[TriageTrendPoint])
def get_triage_trend(db: Session = Depends(get_db), _current_user: User = Depends(get_current_user)):
    """Daily triage counts (from AI assessments) for the last 7 days, oldest first."""
    since = datetime.now(timezone.utc) - timedelta(days=7)
    rows = db.execute(
        select(Prediction.final_triage, Prediction.created_at).where(Prediction.created_at >= since)
    ).all()

    buckets: dict[str, Counter] = {}
    today = datetime.now(timezone.utc).date()
    day_labels = []
    for i in range(6, -1, -1):
        d = today - timedelta(days=i)
        label = d.strftime("%a")
        day_labels.append((d, label))
        buckets[label] = Counter()

    for triage, created_at in rows:
        d = created_at.date() if hasattr(created_at, "date") else created_at
        label = d.strftime("%a")
        if label in buckets:
            buckets[label][triage] += 1

    return [
        TriageTrendPoint(
            day=label,
            critical=buckets[label].get("critical", 0),
            moderate=buckets[label].get("moderate", 0),
            stable=buckets[label].get("stable", 0),
        )
        for _d, label in day_labels
    ]


@router.get("/village-caseload", response_model=list[VillageCaseload])
def get_village_caseload(db: Session = Depends(get_db), _current_user: User = Depends(get_current_user)):
    """Patient case counts grouped by village, descending."""
    rows = db.execute(
        select(Patient.village, func.count().label("cases"))
        .group_by(Patient.village)
        .order_by(func.count().desc())
    ).all()
    return [VillageCaseload(village=village, cases=cases) for village, cases in rows]


@router.get("/triage-split", response_model=list[TriageSplitSlice])
def get_triage_split(db: Session = Depends(get_db), _current_user: User = Depends(get_current_user)):
    """Current proportion of patients in each triage bucket, for a donut/pie chart."""
    rows = dict(
        db.execute(select(Patient.current_triage, func.count()).group_by(Patient.current_triage)).all()
    )
    ordered = [("Stable", "stable"), ("Moderate", "moderate"), ("Critical", "critical")]
    return [
        TriageSplitSlice(name=label, value=rows.get(key, 0), color=TRIAGE_COLORS[key]) for label, key in ordered
    ]
