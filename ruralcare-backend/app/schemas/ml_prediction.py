from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.models.patient import Gender

KNOWN_SYMPTOMS = {
    "chest_pain",
    "breathlessness",
    "fever",
    "high_fever",
    "vomiting",
    "diarrhea",
    "dehydration",
    "persistent_cough",
    "dizziness",
    "lethargy",
    "seizure",
    "unconscious",
    "severe_bleeding",
    "abdominal_pain",
    "joint_pain",
    "rash",
}

KNOWN_MEDICAL_HISTORY = {
    "diabetes",
    "hypertension",
    "heart_disease",
    "asthma_or_copd",
    "kidney_disease",
    "pregnancy",
}


def _normalize_tags(values: list[str]) -> list[str]:
    """Lower-cases and underscores free-text tags (e.g. "Chest Pain" ->
    "chest_pain") so casual input from a UI still matches the model's
    trained vocabulary where possible."""
    normalized = []
    for v in values:
        if not v or not v.strip():
            continue
        tag = v.strip().lower().replace(" ", "_").replace("-", "_")
        if tag not in normalized:
            normalized.append(tag)
    return normalized


class BloodPressure(BaseModel):
    systolic: int = Field(ge=60, le=260, description="Systolic blood pressure, mmHg")
    diastolic: int = Field(ge=30, le=160, description="Diastolic blood pressure, mmHg")

    @model_validator(mode="after")
    def diastolic_below_systolic(self):
        if self.diastolic >= self.systolic:
            raise ValueError("Diastolic pressure must be lower than systolic pressure.")
        return self


class MLPredictionRequest(BaseModel):
    """Input for a single triage risk prediction."""

    patient_id: int | None = Field(
        default=None, description="Optional — link this assessment to an existing patient record."
    )
    age: int = Field(ge=0, le=130)
    gender: Gender
    symptoms: list[str] = Field(
        default_factory=list, description="Free-text symptom tags, e.g. ['chest pain', 'breathlessness']"
    )
    temperature_c: float = Field(ge=30.0, le=45.0, description="Body temperature in Celsius")
    blood_pressure: BloodPressure
    heart_rate_bpm: int = Field(ge=20, le=250, description="Heart rate, beats per minute")
    spo2_pct: int = Field(
        default=98,
        ge=50,
        le=100,
        description=(
            "Blood oxygen saturation, %. Optional — defaults to 98 (normal) if not supplied, since "
            "it isn't part of the standard input set for this endpoint. Providing a real pulse "
            "oximeter reading when available will improve prediction accuracy, especially for "
            "respiratory presentations."
        ),
    )
    medical_history: list[str] = Field(
        default_factory=list, description="Known chronic conditions, e.g. ['diabetes', 'hypertension']"
    )
    pain_level: int = Field(ge=0, le=10, description="Self-reported pain on a 0-10 scale")

    @field_validator("symptoms", "medical_history")
    @classmethod
    def normalize_lists(cls, v: list[str]) -> list[str]:
        return _normalize_tags(v)


class MLPredictionResponse(BaseModel):
    """Output of a triage risk prediction."""

    model_config = ConfigDict(from_attributes=True)

    id: int | None = None
    patient_id: int | None = None

    risk_level: str = Field(description="'stable', 'moderate', or 'critical'")
    confidence: float = Field(description="Ensemble model's probability for the predicted risk level (0-1)")
    reason: str = Field(description="Human-readable explanation of what drove this classification")
    first_aid: str = Field(description="Immediate first-aid steps appropriate for this risk level and presentation")
    referral_advice: str = Field(description="Recommended next step for care (emergency / same-day / routine)")

    # Additional transparency fields — not in the minimal required output,
    # but useful for a UI to show its work and build trust in the model.
    probabilities: dict[str, float]
    model_agreement: bool
    decision_tree_risk_level: str
    decision_tree_confidence: float
    random_forest_risk_level: str
    random_forest_confidence: float

    created_at: datetime | None = None


class MLPredictionListResponse(BaseModel):
    total: int
    page: int
    page_size: int
    items: list[MLPredictionResponse]
