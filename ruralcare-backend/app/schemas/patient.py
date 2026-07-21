from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.models.patient import Gender, TriageLevel


class PatientBase(BaseModel):
    name: str = Field(min_length=2, max_length=150)
    age: int = Field(ge=0, le=130)
    gender: Gender
    village: str = Field(min_length=2, max_length=120)
    phone: str | None = Field(default=None, max_length=20)
    abha_id: str | None = Field(default=None, max_length=40)
    condition: str | None = Field(default=None, max_length=255)

    @field_validator("phone")
    @classmethod
    def validate_phone(cls, v: str | None) -> str | None:
        if v is None or v == "":
            return v
        digits = "".join(ch for ch in v if ch.isdigit())
        if len(digits) < 7:
            raise ValueError("Phone number looks too short to be valid")
        return v


class PatientCreate(PatientBase):
    pass


class PatientUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=2, max_length=150)
    age: int | None = Field(default=None, ge=0, le=130)
    gender: Gender | None = None
    village: str | None = Field(default=None, min_length=2, max_length=120)
    phone: str | None = Field(default=None, max_length=20)
    abha_id: str | None = Field(default=None, max_length=40)
    condition: str | None = Field(default=None, max_length=255)
    current_triage: TriageLevel | None = None


class PatientOut(PatientBase):
    model_config = ConfigDict(from_attributes=True)

    id: int
    display_id: str
    current_triage: TriageLevel
    created_at: datetime
    updated_at: datetime


class PatientListResponse(BaseModel):
    total: int
    page: int
    page_size: int
    items: list[PatientOut]
