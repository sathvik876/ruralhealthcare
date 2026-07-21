"""
clinical_advisor.py
--------------------
Turns a raw ML prediction (risk level + engineered features) into the
human-facing fields the API needs to return: `reason`, `first_aid`, and
`referral_advice`.

This is deliberately rule-based and deterministic — NOT a call to any
external AI/LLM API — so the same input always produces the same
explanation, and every sentence traces back to a specific triggered flag,
symptom, or comorbidity that a clinician can audit. Keeping this logic
separate from `inference.py` also means it can be updated (new advice
wording, new symptom coverage) without touching or retraining the model.
"""
from app.ml.feature_engineering import HIGH_IMPACT_HISTORY

# --- Human-readable labels for engineered flags / symptoms -----------------

FLAG_LABELS = {
    "flag_severe_hypoxia": "critically low blood oxygen (SpO2 below 90%)",
    "flag_hypoxia": "low blood oxygen (SpO2 below 94%)",
    "flag_hypertensive_crisis": "a hypertensive crisis (very high blood pressure)",
    "flag_hypotension": "low blood pressure",
    "flag_shock_risk": "signs consistent with shock (low blood pressure with a fast pulse)",
    "flag_high_fever": "a high fever (39.5°C or above)",
    "flag_fever": "fever",
    "flag_hypothermia": "dangerously low body temperature",
    "flag_tachycardia": "a fast heart rate (100 bpm or above)",
    "flag_bradycardia": "a slow heart rate (50 bpm or below)",
}

SYMPTOM_LABELS = {
    "chest_pain": "chest pain",
    "breathlessness": "breathlessness",
    "unconscious": "unresponsiveness",
    "seizure": "a seizure",
    "severe_bleeding": "severe bleeding",
    "dehydration": "signs of dehydration",
    "lethargy": "lethargy",
    "vomiting": "vomiting",
    "diarrhea": "diarrhea",
    "persistent_cough": "a persistent cough",
    "dizziness": "dizziness",
    "abdominal_pain": "abdominal pain",
}

HISTORY_LABELS = {
    "heart_disease": "a history of heart disease",
    "kidney_disease": "a history of kidney disease",
    "asthma_or_copd": "a history of asthma/COPD",
    "diabetes": "a history of diabetes",
    "hypertension": "a history of hypertension",
    "pregnancy": "pregnancy",
}

# Flags ordered by how much they should dominate the explanation when several
# are true at once (most clinically urgent first).
FLAG_PRIORITY = [
    "flag_severe_hypoxia",
    "flag_shock_risk",
    "flag_hypertensive_crisis",
    "flag_hypoxia",
    "flag_hypotension",
    "flag_bradycardia",
    "flag_tachycardia",
    "flag_high_fever",
    "flag_hypothermia",
    "flag_fever",
]


def _contributing_factors(engineered_features: dict, symptoms: list[str], medical_history: list[str], pain_level: int) -> list[str]:
    factors: list[str] = []

    for flag in FLAG_PRIORITY:
        if engineered_features.get(flag):
            factors.append(FLAG_LABELS[flag])

    # Critical-leaning symptoms first, in the order the caller supplied them.
    critical_symptoms = [s for s in symptoms if s in {"chest_pain", "breathlessness", "seizure", "unconscious", "severe_bleeding"}]
    other_symptoms = [s for s in symptoms if s not in critical_symptoms]
    for s in critical_symptoms + other_symptoms:
        label = SYMPTOM_LABELS.get(s, s.replace("_", " "))
        if label not in factors:
            factors.append(label)

    if pain_level is not None and pain_level >= 7:
        factors.append(f"a self-reported pain level of {pain_level}/10")

    high_impact_present = [h for h in medical_history if h in HIGH_IMPACT_HISTORY]
    for h in high_impact_present:
        factors.append(HISTORY_LABELS.get(h, h.replace("_", " ")))

    return factors


def build_reason(
    risk_level: str,
    confidence: float,
    model_agreement: bool,
    engineered_features: dict,
    symptoms: list[str],
    medical_history: list[str],
    pain_level: int,
) -> str:
    factors = _contributing_factors(engineered_features, symptoms, medical_history, pain_level)

    if factors:
        # Cap at 4 factors so the explanation stays readable even when many
        # things are flagged at once.
        shown = factors[:4]
        factor_text = ", ".join(shown[:-1]) + (" and " + shown[-1] if len(shown) > 1 else shown[0])
        base = f"The model assessed this case as {risk_level.upper()} risk primarily due to {factor_text}."
    else:
        base = (
            f"The model assessed this case as {risk_level.upper()} risk. Vitals and reported symptoms "
            "are within the range typically associated with this risk band, without any single "
            "dominant red-flag finding."
        )

    confidence_pct = round(confidence * 100)
    agreement_note = (
        "Both the Decision Tree and Random Forest models independently agreed on this classification."
        if model_agreement
        else "Note: the Decision Tree and Random Forest models did not fully agree on this case, "
        "which suggests it sits closer to a borderline/ambiguous presentation — clinical judgement "
        "is especially important here."
    )

    return f"{base} Model confidence: {confidence_pct}%. {agreement_note}"


# --- First aid ---------------------------------------------------------

_BASELINE_FIRST_AID = {
    "critical": [
        "Do not leave the patient unattended.",
        "Keep the patient still and as calm as possible; avoid unnecessary movement.",
        "Do not give food, water, or oral medication if the patient is unconscious, seizing, or vomiting.",
    ],
    "moderate": [
        "Keep the patient resting in a comfortable position.",
        "Monitor temperature, pulse, and breathing every 30-60 minutes.",
        "Encourage fluids if the patient is conscious and able to swallow safely.",
    ],
    "stable": [
        "Continue routine monitoring and self-care as appropriate for the reported condition.",
        "Encourage rest, hydration, and a normal diet as tolerated.",
    ],
}

_SYMPTOM_FIRST_AID = {
    "chest_pain": "Have the patient sit upright in a comfortable position; do not let them exert themselves.",
    "breathlessness": "Loosen tight clothing and help the patient into an upright or semi-upright position to ease breathing.",
    "severe_bleeding": "Apply firm, direct pressure to the wound with a clean cloth; do not remove an embedded object.",
    "seizure": "Move nearby objects out of the way, do not restrain the patient, and place them on their side once the seizure ends.",
    "unconscious": "Check breathing, place in the recovery position if breathing normally, and prepare for CPR if not.",
    "high_fever": "Use tepid sponging and light clothing to help reduce temperature; do not use ice-cold water.",
    "vomiting": "Keep the patient hydrated with small, frequent sips of oral rehydration solution if tolerated.",
    "diarrhea": "Start oral rehydration solution immediately to prevent dehydration.",
    "dehydration": "Begin oral rehydration solution in small frequent sips; seek urgent care if the patient cannot keep fluids down.",
}

_FLAG_FIRST_AID = {
    "flag_severe_hypoxia": "If a pulse oximeter and oxygen support are available locally, apply supplemental oxygen while arranging transport.",
    "flag_shock_risk": "Lay the patient flat and raise the legs slightly if there is no suspected spinal injury, and keep them warm.",
    "flag_hypertensive_crisis": "Keep the patient calm and seated; avoid strenuous activity while arranging urgent transport.",
    "flag_hypothermia": "Wrap the patient in warm, dry blankets and avoid rapid rewarming.",
}


def build_first_aid(risk_level: str, engineered_features: dict, symptoms: list[str]) -> str:
    steps = list(_BASELINE_FIRST_AID.get(risk_level, _BASELINE_FIRST_AID["moderate"]))

    for flag, advice in _FLAG_FIRST_AID.items():
        if engineered_features.get(flag) and advice not in steps:
            steps.insert(0, advice)

    for symptom in symptoms:
        advice = _SYMPTOM_FIRST_AID.get(symptom)
        if advice and advice not in steps:
            steps.insert(0, advice)

    # Cap to a manageable, prioritized list.
    steps = steps[:5]
    return " ".join(f"{i}. {s}" for i, s in enumerate(steps, start=1))


# --- Referral advice -----------------------------------------------------

_REFERRAL_BY_RISK = {
    "critical": (
        "Emergency referral: call 108 (or your local emergency number) now and transport to the "
        "nearest PHC/hospital with ambulance/emergency services without delay. Do not wait for a "
        "scheduled appointment."
    ),
    "moderate": (
        "Same-day clinical referral recommended: arrange a consultation with a doctor or ANM/CHO "
        "today, or the next available clinic session if none is available today. Monitor closely "
        "in the meantime and escalate immediately if symptoms worsen."
    ),
    "stable": (
        "Routine follow-up: no urgent referral needed based on current findings. Advise a routine "
        "clinic visit if symptoms persist beyond a few days or worsen at any point."
    ),
}


def build_referral_advice(risk_level: str, medical_history: list[str], engineered_features: dict) -> str:
    advice = _REFERRAL_BY_RISK.get(risk_level, _REFERRAL_BY_RISK["moderate"])

    extra_notes = []
    if "pregnancy" in medical_history and risk_level != "stable":
        extra_notes.append("Given the pregnancy, prioritize referral to a facility with obstetric care available.")
    if engineered_features.get("flag_hypertensive_crisis"):
        extra_notes.append("Blood pressure readings indicate a hypertensive crisis — this alone warrants urgent evaluation regardless of other findings.")
    if "heart_disease" in medical_history and risk_level == "critical":
        extra_notes.append("Known cardiac history combined with this presentation warrants treating this as a possible acute cardiac event until ruled out.")

    if extra_notes:
        return advice + " " + " ".join(extra_notes)
    return advice
