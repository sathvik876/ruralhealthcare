"""
inference.py
------------
Pure ML inference for a single patient record: Decision Tree + Random
Forest + soft-voting ensemble, using the same feature engineering that
produced the training data.

This module does not know about FastAPI, HTTP, or the database — it is
one function, `predict_risk()`, that takes plain Python values in and
returns a plain dict out, so it's directly unit-testable and reusable.
"""
from dataclasses import dataclass

import numpy as np

from app.ml.feature_engineering import align_to_columns, engineer_record
from app.ml.model_loader import get_model_bundle


@dataclass
class MLPredictionResult:
    risk_level: str
    confidence: float
    probabilities: dict[str, float]
    model_agreement: bool
    decision_tree_risk_level: str
    decision_tree_confidence: float
    random_forest_risk_level: str
    random_forest_confidence: float
    engineered_features: dict  # kept for the clinical_advisor to explain the "reason"


def predict_risk(
    age: int,
    gender: str,
    temperature_c: float,
    pulse_bpm: int,
    spo2_pct: int,
    bp_systolic: int,
    bp_diastolic: int,
    pain_level: int,
    symptoms: list[str],
    medical_history: list[str],
) -> MLPredictionResult:
    bundle = get_model_bundle()

    feature_row = engineer_record(
        age=age,
        gender=gender,
        temperature_c=temperature_c,
        pulse_bpm=pulse_bpm,
        spo2_pct=spo2_pct,
        symptom_list=symptoms,
        bp_systolic=bp_systolic,
        bp_diastolic=bp_diastolic,
        pain_level=pain_level,
        history_list=medical_history,
    )
    X = align_to_columns(feature_row, bundle["feature_columns"])

    dt_model = bundle["decision_tree"]
    rf_model = bundle["random_forest"]
    weights = bundle["ensemble_weights"]

    dt_proba = dt_model.predict_proba(X)[0]
    rf_proba = rf_model.predict_proba(X)[0]
    # Both models expose classes_ in the same (alphabetically sorted) order
    # since they were fit on the same labels, so the arrays line up directly.
    classes = list(rf_model.classes_)

    ensemble_proba = weights["decision_tree"] * dt_proba + weights["random_forest"] * rf_proba
    ensemble_idx = int(np.argmax(ensemble_proba))
    dt_idx = int(np.argmax(dt_proba))
    rf_idx = int(np.argmax(rf_proba))

    return MLPredictionResult(
        risk_level=classes[ensemble_idx],
        confidence=round(float(ensemble_proba[ensemble_idx]), 4),
        probabilities={c: round(float(p), 4) for c, p in zip(classes, ensemble_proba)},
        model_agreement=bool(dt_idx == rf_idx),
        decision_tree_risk_level=classes[dt_idx],
        decision_tree_confidence=round(float(dt_proba[dt_idx]), 4),
        random_forest_risk_level=classes[rf_idx],
        random_forest_confidence=round(float(rf_proba[rf_idx]), 4),
        engineered_features=feature_row,
    )
