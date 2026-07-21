"""
feature_engineering.py
----------------------
NOTE: this file is a verbatim copy of
`ruralcare-ai-engine/src/feature_engineering.py` (kept in sync manually).
It must stay byte-for-byte identical to whatever encoding logic produced
`app/ml/artifacts/model_bundle.joblib`, since that's the contract that
makes the saved model's feature columns line up with what this API sends
it at inference time. If you retrain the model with different features,
copy this file over again together with the new model_bundle.joblib.

Turns raw patient records (vitals + free-form symptom list + demographics)
into the numeric feature matrix the models are trained on.

This module is imported by BOTH train.py and predict.py so the exact same
encoding logic runs at training time and at inference time — the single
most common source of silent bugs in ML pipelines is encoding drift
between train and serve, so there is deliberately only one implementation
of it, here.

Feature groups produced
------------------------
1. Raw vitals            : age, temperature_c, pulse_bpm, spo2_pct
2. Symptom encoding       : one binary column per symptom in SYMPTOM_VOCAB
                            (multi-label "multi-hot" encoding — a patient
                            can have several symptoms at once, so this is
                            not a one-hot/single-category encoding)
3. Demographic encoding   : one-hot columns for gender and age bucket
4. Derived clinical flags : fever/hypoxia/tachycardia/etc. booleans that
                            encode simple domain thresholds directly, which
                            helps tree models split efficiently even on
                            noisy continuous vitals
5. Composite risk signal  : a single weighted-sum feature blending vitals
                            and symptom severity — one more signal among
                            many, not a stand-in for the label (label noise
                            in generate_dataset.py keeps this from being a
                            trivial predictor)

Note on `village`: intentionally NOT used as a model feature. It's kept in
the raw dataset for analytics/reporting, but including a patient's village
as a predictor of medical risk would encode geography as a proxy for risk
without a clinical justification, which is exactly the kind of spurious
correlation a triage model should not learn from.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SYMPTOM_VOCAB = [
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
]

CRITICAL_LEANING_SYMPTOMS = {"chest_pain", "breathlessness", "seizure", "unconscious", "severe_bleeding"}

MEDICAL_HISTORY_VOCAB = [
    "diabetes",
    "hypertension",
    "heart_disease",
    "asthma_or_copd",
    "kidney_disease",
    "pregnancy",
]

# Comorbidities that meaningfully raise risk when combined with certain
# presentations (used only for the human-readable "reason" text generated
# in the API layer, not for feature encoding itself).
HIGH_IMPACT_HISTORY = {"heart_disease", "kidney_disease", "asthma_or_copd"}

GENDER_VOCAB = ["Male", "Female", "Other"]
AGE_BUCKETS = ["infant", "child", "adult", "elderly"]


def parse_symptom_string(symptoms: str | float | None) -> list[str]:
    """Parses the semicolon-separated `symptoms` column back into a list."""
    if symptoms is None or (isinstance(symptoms, float) and np.isnan(symptoms)) or symptoms == "":
        return []
    return [s.strip() for s in str(symptoms).split(";") if s.strip()]


def parse_history_string(medical_history: str | float | None) -> list[str]:
    """Parses the semicolon-separated `medical_history` column back into a list."""
    if (
        medical_history is None
        or (isinstance(medical_history, float) and np.isnan(medical_history))
        or medical_history == ""
    ):
        return []
    return [s.strip() for s in str(medical_history).split(";") if s.strip()]


def age_bucket(age: int | float) -> str:
    if age < 5:
        return "infant"
    if age < 13:
        return "child"
    if age < 60:
        return "adult"
    return "elderly"


def encode_symptoms(symptom_list: list[str]) -> dict:
    """Multi-hot encoding: one binary flag per known symptom."""
    active = set(symptom_list)
    return {f"symptom_{s}": int(s in active) for s in SYMPTOM_VOCAB}


def encode_medical_history(history_list: list[str]) -> dict:
    """Multi-hot encoding: one binary flag per known chronic condition."""
    active = set(history_list)
    return {f"history_{h}": int(h in active) for h in MEDICAL_HISTORY_VOCAB}


def _derived_clinical_flags(
    temperature_c: float, pulse_bpm: int, spo2_pct: int, bp_systolic: int, bp_diastolic: int
) -> dict:
    return {
        "flag_fever": int(temperature_c >= 38.0),
        "flag_high_fever": int(temperature_c >= 39.5),
        "flag_hypothermia": int(temperature_c <= 35.0),
        "flag_tachycardia": int(pulse_bpm >= 100),
        "flag_bradycardia": int(pulse_bpm <= 50),
        "flag_hypoxia": int(spo2_pct < 94),
        "flag_severe_hypoxia": int(spo2_pct < 90),
        "flag_hypertensive_crisis": int(bp_systolic >= 180 or bp_diastolic >= 120),
        "flag_hypertension": int(bp_systolic >= 140 or bp_diastolic >= 90),
        "flag_hypotension": int(bp_systolic <= 90),
        "flag_shock_risk": int(bp_systolic <= 90 and pulse_bpm >= 100),
    }


def _composite_risk_signal(
    temperature_c: float,
    pulse_bpm: int,
    spo2_pct: int,
    bp_systolic: int,
    bp_diastolic: int,
    pain_level: int,
    symptom_list: list[str],
    history_list: list[str],
) -> float:
    """A single hand-crafted continuous feature blending vitals distance
    from normal ranges with symptom severity, blood pressure abnormality,
    pain, and comorbidity load. One input signal among many for the
    models — not a proxy for the label itself."""
    temp_component = max(0.0, (temperature_c - 37.0)) * 0.6 + max(0.0, (35.0 - temperature_c)) * 0.8
    pulse_component = max(0.0, (pulse_bpm - 90)) * 0.02 + max(0.0, (55 - pulse_bpm)) * 0.03
    spo2_component = max(0.0, (96 - spo2_pct)) * 0.35

    bp_component = max(0.0, (bp_systolic - 140)) * 0.02 + max(0.0, (90 - bp_systolic)) * 0.04
    pain_component = pain_level * 0.12

    critical_hits = sum(1 for s in symptom_list if s in CRITICAL_LEANING_SYMPTOMS)
    symptom_component = min(len(symptom_list), 6) * 0.3 + critical_hits * 1.2

    history_component = sum(0.4 for h in history_list if h in HIGH_IMPACT_HISTORY)

    return round(
        temp_component
        + pulse_component
        + spo2_component
        + bp_component
        + pain_component
        + symptom_component
        + history_component,
        3,
    )


def engineer_record(
    age: int,
    gender: str,
    temperature_c: float,
    pulse_bpm: int,
    spo2_pct: int,
    symptom_list: list[str],
    bp_systolic: int = 118,
    bp_diastolic: int = 76,
    pain_level: int = 0,
    history_list: list[str] | None = None,
) -> dict:
    """Builds the full engineered feature dict for a single patient record.

    bp_systolic/bp_diastolic/pain_level/history_list default to
    population-normal values so older callers that don't pass them (e.g.
    quick experiments) still work, but predict.py and train.py always pass
    real values end to end."""
    history_list = history_list or []

    row = {
        "age": age,
        "temperature_c": temperature_c,
        "pulse_bpm": pulse_bpm,
        "spo2_pct": spo2_pct,
        "bp_systolic": bp_systolic,
        "bp_diastolic": bp_diastolic,
        "pain_level": pain_level,
        "symptom_count": len(symptom_list),
        "critical_symptom_count": sum(1 for s in symptom_list if s in CRITICAL_LEANING_SYMPTOMS),
        "history_count": len(history_list),
        "composite_risk_signal": _composite_risk_signal(
            temperature_c, pulse_bpm, spo2_pct, bp_systolic, bp_diastolic, pain_level, symptom_list, history_list
        ),
    }
    row.update(_derived_clinical_flags(temperature_c, pulse_bpm, spo2_pct, bp_systolic, bp_diastolic))
    row.update(encode_symptoms(symptom_list))
    row.update(encode_medical_history(history_list))

    bucket = age_bucket(age)
    for b in AGE_BUCKETS:
        row[f"age_bucket_{b}"] = int(bucket == b)

    for g in GENDER_VOCAB:
        row[f"gender_{g}"] = int(gender == g)

    return row


def engineer_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Batch version of engineer_record() used by train.py, applied over an
    entire raw dataset (as produced by generate_dataset.py)."""
    records = []
    for _, r in df.iterrows():
        symptom_list = parse_symptom_string(r.get("symptoms", ""))
        history_list = parse_history_string(r.get("medical_history", ""))
        records.append(
            engineer_record(
                age=int(r["age"]),
                gender=str(r["gender"]),
                temperature_c=float(r["temperature_c"]),
                pulse_bpm=int(r["pulse_bpm"]),
                spo2_pct=int(r["spo2_pct"]),
                symptom_list=symptom_list,
                bp_systolic=int(r.get("bp_systolic", 118)),
                bp_diastolic=int(r.get("bp_diastolic", 76)),
                pain_level=int(r.get("pain_level", 0)),
                history_list=history_list,
            )
        )
    return pd.DataFrame.from_records(records)


def feature_columns() -> list[str]:
    """Canonical, stable column order for the engineered feature matrix.
    train.py saves this exact list into the model bundle so predict.py can
    always reindex a single record's features into the same order/shape
    the model was trained on, regardless of dict insertion order."""
    sample = engineer_record(30, "Female", 37.0, 80, 98, [], 118, 76, 0, [])
    return list(sample.keys())


def align_to_columns(feature_row: dict, columns: list[str]) -> pd.DataFrame:
    """Reindexes a single engineered record to the training column order,
    filling anything unexpected/missing with 0. Used at prediction time."""
    df = pd.DataFrame([feature_row])
    return df.reindex(columns=columns, fill_value=0)
