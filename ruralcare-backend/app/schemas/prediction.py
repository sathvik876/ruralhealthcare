from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.models.patient import TriageLevel


class PredictionRequest(BaseModel):
    patient_id: int
    temperature_c: float | None = Field(default=None, ge=25.0, le=45.0)
    pulse_bpm: int | None = Field(default=None, ge=20, le=250)
    spo2_pct: int | None = Field(default=None, ge=50, le=100)
    symptoms_text: str | None = Field(default=None, max_length=2000)
    symptom_tags: list[str] = Field(default_factory=list)

    @field_validator("symptom_tags")
    @classmethod
    def clean_tags(cls, v: list[str]) -> list[str]:
        return [tag.strip() for tag in v if tag and tag.strip()]

    @model_validator(mode="after")
    def require_some_clinical_input(self):
        has_vitals = any(x is not None for x in (self.temperature_c, self.pulse_bpm, self.spo2_pct))
        has_symptoms = bool((self.symptoms_text or "").strip()) or bool(self.symptom_tags)
        if not has_vitals and not has_symptoms:
            raise ValueError("Provide at least one vital sign or a symptom description/tag to run an assessment.")
        return self


class PredictionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    patient_id: int
    temperature_c: float | None
    pulse_bpm: int | None
    spo2_pct: int | None
    symptoms_text: str | None
    symptom_tags: str | None
    ml_confidence: float
    ml_class: str
    rule_override_triggered: bool
    rule_override_reason: str | None
    final_triage: str
    recommended_action: str
    model_version: str
    clinician_override: bool
    clinician_override_triage: str | None
    clinician_override_note: str | None
    created_at: datetime


class ClinicalOverrideRequest(BaseModel):
    override_triage: TriageLevel
    note: str = Field(min_length=5, max_length=1000)


class PredictionListResponse(BaseModel):
    total: int
    page: int
    page_size: int
    items: list[PredictionOut]
