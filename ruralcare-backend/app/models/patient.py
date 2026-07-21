"""
Patient model: core demographic + intake record for a rural patient.
"""
import enum
from datetime import datetime

from sqlalchemy import DateTime, Enum, ForeignKey, Integer, String, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base_class import Base


class Gender(str, enum.Enum):
    MALE = "Male"
    FEMALE = "Female"
    OTHER = "Other"


class TriageLevel(str, enum.Enum):
    CRITICAL = "critical"
    MODERATE = "moderate"
    STABLE = "stable"


class Patient(Base):
    __tablename__ = "patients"

    id: Mapped[int] = mapped_column(primary_key=True, index=True)
    display_id: Mapped[str] = mapped_column(String(20), unique=True, index=True, nullable=False)

    name: Mapped[str] = mapped_column(String(150), nullable=False)
    age: Mapped[int] = mapped_column(Integer, nullable=False)
    gender: Mapped[Gender] = mapped_column(Enum(Gender), nullable=False)
    village: Mapped[str] = mapped_column(String(120), nullable=False, index=True)
    phone: Mapped[str | None] = mapped_column(String(20), nullable=True)
    abha_id: Mapped[str | None] = mapped_column(String(40), nullable=True)
    condition: Mapped[str | None] = mapped_column(String(255), nullable=True)

    current_triage: Mapped[TriageLevel] = mapped_column(
        Enum(TriageLevel), default=TriageLevel.STABLE, nullable=False
    )

    created_by_id: Mapped[int | None] = mapped_column(ForeignKey("users.id"), nullable=True)
    created_by: Mapped["User"] = relationship(back_populates="patients", lazy="selectin")

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    predictions: Mapped[list["Prediction"]] = relationship(
        back_populates="patient", lazy="selectin", cascade="all, delete-orphan"
    )
