"""
Hybrid triage assessment engine.

This mirrors the "rule-engine + ML hybrid" described in the RuralCare AI
frontend: a small set of deterministic safety rules can force a Critical
classification regardless of what the statistical model says, because in
a rural/offline setting false negatives on emergencies are far more
dangerous than false positives.

The "ML model" here is a deterministic, explainable weighted-risk scorer
rather than a trained neural network — it stands in for an on-device
model artifact and is easy to swap out later for a real one without
touching any API/schema code, since callers only depend on `assess()`.
"""
from dataclasses import dataclass, field

CRITICAL_KEYWORDS = [
    "chest pain",
    "breathless",
    "breathlessness",
    "not breathing",
    "unconscious",
    "unresponsive",
    "seizure",
    "convulsion",
    "severe bleeding",
    "blue lips",
    "cyanosis",
    "stroke",
    "paralysis",
    "severe dehydration",
]

MODERATE_KEYWORDS = [
    "fever",
    "vomiting",
    "diarrhea",
    "dehydration",
    "persistent cough",
    "abdominal pain",
    "dizziness",
    "lethargy",
    "high fever",
]

MODEL_VERSION = "ruralcare-triage-sim-1.0"


@dataclass
class TriageResult:
    ml_confidence: float
    ml_class: str
    rule_override_triggered: bool
    rule_override_reason: str | None
    final_triage: str
    recommended_action: str
    model_version: str = MODEL_VERSION
    matched_symptoms: list[str] = field(default_factory=list)


def _normalize_text(symptoms_text: str | None, symptom_tags: list[str]) -> str:
    parts = [symptoms_text or ""] + list(symptom_tags or [])
    return " ".join(parts).lower()


def _vital_risk_score(temperature_c: float | None, pulse_bpm: int | None, spo2_pct: int | None) -> float:
    """Returns a 0..1 risk contribution purely from vitals, based on distance from normal ranges."""
    score = 0.0
    weight_total = 0.0

    if temperature_c is not None:
        weight_total += 1
        if temperature_c >= 39.5:
            score += 1.0
        elif temperature_c >= 38.0:
            score += 0.55
        elif temperature_c <= 35.0:
            score += 0.85
        else:
            score += 0.05

    if pulse_bpm is not None:
        weight_total += 1
        if pulse_bpm >= 130 or pulse_bpm <= 45:
            score += 1.0
        elif pulse_bpm >= 100 or pulse_bpm <= 55:
            score += 0.5
        else:
            score += 0.05

    if spo2_pct is not None:
        weight_total += 1.2
        if spo2_pct < 90:
            score += 1.2
        elif spo2_pct < 94:
            score += 0.75
        elif spo2_pct < 96:
            score += 0.3
        else:
            score += 0.0

    if weight_total == 0:
        return 0.0
    return min(score / weight_total, 1.0)


def _symptom_risk_score(normalized_text: str) -> float:
    critical_hits = sum(1 for kw in CRITICAL_KEYWORDS if kw in normalized_text)
    moderate_hits = sum(1 for kw in MODERATE_KEYWORDS if kw in normalized_text)

    if critical_hits >= 2:
        return 1.0
    if critical_hits == 1:
        return 0.8
    if moderate_hits >= 2:
        return 0.55
    if moderate_hits == 1:
        return 0.35
    return 0.05


def _matched_symptoms(normalized_text: str) -> list[str]:
    return [kw for kw in (CRITICAL_KEYWORDS + MODERATE_KEYWORDS) if kw in normalized_text]


def _check_rule_overrides(
    temperature_c: float | None,
    pulse_bpm: int | None,
    spo2_pct: int | None,
    normalized_text: str,
) -> tuple[bool, str | None]:
    """Hard safety rules — any one of these forces a Critical classification."""
    has_critical_symptom = any(kw in normalized_text for kw in CRITICAL_KEYWORDS)

    if spo2_pct is not None and spo2_pct < 90:
        return True, "SpO2 below 90% — hypoxemia threshold breached."

    if spo2_pct is not None and spo2_pct < 94 and has_critical_symptom:
        return True, "Low SpO2 combined with a critical symptom pattern (e.g. chest pain / breathlessness)."

    if temperature_c is not None and temperature_c >= 40.0:
        return True, "Temperature at or above 40.0°C — hyperpyrexia threshold breached."

    if pulse_bpm is not None and (pulse_bpm >= 150 or pulse_bpm <= 40):
        return True, "Pulse rate outside safe physiological range."

    if has_critical_symptom and (
        "chest pain" in normalized_text or "not breathing" in normalized_text or "unconscious" in normalized_text
    ):
        return True, "Symptom pattern matches a possible acute emergency requiring immediate escalation."

    return False, None


def _recommended_action(final_triage: str) -> str:
    if final_triage == "critical":
        return "Call 108 emergency services and route to the nearest PHC/ambulance bay immediately."
    if final_triage == "moderate":
        return "Schedule a same-day follow-up with a clinician; monitor vitals every few hours."
    return "Routine care — advise self-monitoring and a follow-up visit if symptoms persist or worsen."


def assess(
    temperature_c: float | None,
    pulse_bpm: int | None,
    spo2_pct: int | None,
    symptoms_text: str | None,
    symptom_tags: list[str] | None = None,
) -> TriageResult:
    symptom_tags = symptom_tags or []
    normalized_text = _normalize_text(symptoms_text, symptom_tags)

    vital_score = _vital_risk_score(temperature_c, pulse_bpm, spo2_pct)
    symptom_score = _symptom_risk_score(normalized_text)

    # Weighted blend: vitals and symptoms both matter, symptoms slightly favored
    # since they capture context vitals alone can't (e.g. mechanism of injury).
    combined_score = (vital_score * 0.45) + (symptom_score * 0.55)
    confidence = round(min(0.55 + combined_score * 0.44, 0.99), 3)

    if combined_score >= 0.65:
        ml_class = "critical"
    elif combined_score >= 0.35:
        ml_class = "moderate"
    else:
        ml_class = "stable"

    rule_triggered, rule_reason = _check_rule_overrides(temperature_c, pulse_bpm, spo2_pct, normalized_text)

    final_triage = "critical" if rule_triggered else ml_class

    return TriageResult(
        ml_confidence=confidence,
        ml_class=ml_class,
        rule_override_triggered=rule_triggered,
        rule_override_reason=rule_reason,
        final_triage=final_triage,
        recommended_action=_recommended_action(final_triage),
        matched_symptoms=_matched_symptoms(normalized_text),
    )
