"""
Prediction model: a single AI triage assessment run against a patient's
vitals + symptoms, including the rule-engine outcome, the simulated ML
classification, and any clinician override.
"""
from datetime import datetime

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base_class import Base


class Prediction(Base):
    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(primary_key=True, index=True)

    patient_id: Mapped[int] = mapped_column(ForeignKey("patients.id", ondelete="CASCADE"), nullable=False)
    patient: Mapped["Patient"] = relationship(back_populates="predictions", lazy="selectin")

    # Inputs
    temperature_c: Mapped[float | None] = mapped_column(Float, nullable=True)
    pulse_bpm: Mapped[int | None] = mapped_column(Integer, nullable=True)
    spo2_pct: Mapped[int | None] = mapped_column(Integer, nullable=True)
    symptoms_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    symptom_tags: Mapped[str | None] = mapped_column(Text, nullable=True)  # comma-separated

    # Outputs
    ml_confidence: Mapped[float] = mapped_column(Float, nullable=False)
    ml_class: Mapped[str] = mapped_column(String(20), nullable=False)
    rule_override_triggered: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    rule_override_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    final_triage: Mapped[str] = mapped_column(String(20), nullable=False)
    recommended_action: Mapped[str] = mapped_column(String(255), nullable=False)
    model_version: Mapped[str] = mapped_column(String(30), default="ruralcare-triage-sim-1.0", nullable=False)

    # Clinical override (human-in-the-loop)
    clinician_override: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    clinician_override_triage: Mapped[str | None] = mapped_column(String(20), nullable=True)
    clinician_override_note: Mapped[str | None] = mapped_column(Text, nullable=True)

    created_by_id: Mapped[int | None] = mapped_column(ForeignKey("users.id"), nullable=True)
    created_by: Mapped["User"] = relationship(back_populates="predictions", lazy="selectin")

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
