"""
MLPrediction model: a persisted record of one call to the trained
Decision Tree / Random Forest ensemble, including the full input and
the generated reason/first-aid/referral text — kept separate from the
`predictions` table (which stores the simulated rule-engine assessments
from the earlier hybrid triage feature) so the two systems' audit trails
don't get mixed together.
"""
from datetime import datetime

from sqlalchemy import DateTime, Float, ForeignKey, Integer, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base_class import Base


class MLPrediction(Base):
    __tablename__ = "ml_predictions"

    id: Mapped[int] = mapped_column(primary_key=True, index=True)

    patient_id: Mapped[int | None] = mapped_column(
        ForeignKey("patients.id", ondelete="SET NULL"), nullable=True, index=True
    )
    patient: Mapped["Patient"] = relationship(lazy="selectin")

    # --- Inputs ---
    age: Mapped[int] = mapped_column(Integer, nullable=False)
    gender: Mapped[str] = mapped_column(String(10), nullable=False)
    symptoms: Mapped[str | None] = mapped_column(Text, nullable=True)  # comma-separated
    temperature_c: Mapped[float] = mapped_column(Float, nullable=False)
    bp_systolic: Mapped[int] = mapped_column(Integer, nullable=False)
    bp_diastolic: Mapped[int] = mapped_column(Integer, nullable=False)
    heart_rate_bpm: Mapped[int] = mapped_column(Integer, nullable=False)
    medical_history: Mapped[str | None] = mapped_column(Text, nullable=True)  # comma-separated
    pain_level: Mapped[int] = mapped_column(Integer, nullable=False)

    # --- Outputs ---
    risk_level: Mapped[str] = mapped_column(String(20), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    reason: Mapped[str] = mapped_column(Text, nullable=False)
    first_aid: Mapped[str] = mapped_column(Text, nullable=False)
    referral_advice: Mapped[str] = mapped_column(Text, nullable=False)

    probabilities_json: Mapped[str] = mapped_column(Text, nullable=False)  # JSON-encoded dict
    model_agreement: Mapped[bool] = mapped_column(nullable=False)
    decision_tree_risk_level: Mapped[str] = mapped_column(String(20), nullable=False)
    decision_tree_confidence: Mapped[float] = mapped_column(Float, nullable=False)
    random_forest_risk_level: Mapped[str] = mapped_column(String(20), nullable=False)
    random_forest_confidence: Mapped[float] = mapped_column(Float, nullable=False)

    created_by_id: Mapped[int | None] = mapped_column(ForeignKey("users.id"), nullable=True)
    created_by: Mapped["User"] = relationship(lazy="selectin")

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
