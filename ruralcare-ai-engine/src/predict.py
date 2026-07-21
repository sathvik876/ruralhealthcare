"""
predict.py
----------
Loads the trained model bundle (models/model_bundle.joblib) and predicts a
risk level for a single patient record.

This is pure ML inference — Decision Tree, Random Forest, and a soft-voting
ensemble of the two — with no hard-coded overrides. It answers "what does
the trained model think?", which is a different (complementary) question
from a rule-engine safety layer would answer; keeping them separate makes
it possible to evaluate the model's real-world accuracy honestly.

Usage
-----
As a library:
    from predict import predict_risk
    result = predict_risk(
        age=62, gender="Female", temperature_c=37.8, pulse_bpm=112,
        spo2_pct=91, symptoms=["chest_pain", "breathlessness", "sweating"]
    )

From the command line (JSON in, JSON out):
    python src/predict.py --age 62 --gender Female --temperature 37.8 \
        --pulse 112 --spo2 91 --symptoms chest_pain breathlessness

    python src/predict.py --demo     # runs a few built-in example cases
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np

from feature_engineering import align_to_columns, engineer_record

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_BUNDLE_PATH = BASE_DIR / "models" / "model_bundle.joblib"

_bundle_cache = None


def _load_bundle():
    global _bundle_cache
    if _bundle_cache is None:
        if not MODEL_BUNDLE_PATH.exists():
            raise FileNotFoundError(
                f"No trained model found at {MODEL_BUNDLE_PATH}. Run `python src/train.py` first."
            )
        _bundle_cache = joblib.load(MODEL_BUNDLE_PATH)
    return _bundle_cache


def predict_risk(
    age: int,
    gender: str,
    temperature_c: float,
    pulse_bpm: int,
    spo2_pct: int,
    symptoms: list[str] | None = None,
    bp_systolic: int = 118,
    bp_diastolic: int = 76,
    pain_level: int = 0,
    medical_history: list[str] | None = None,
) -> dict:
    """
    Runs Decision Tree + Random Forest + ensemble inference for one patient.

    Returns a dict with:
      - risk_level: the ensemble's predicted class ("stable"/"moderate"/"critical")
      - confidence: the ensemble's probability for the predicted class (0-1)
      - probabilities: full ensemble probability distribution over all classes
      - model_agreement: whether Decision Tree and Random Forest predicted
        the same class independently (a useful trust signal — when both
        models agree, the call is more reliable than when they diverge)
      - decision_tree / random_forest: each model's own predicted class +
        probability distribution, for transparency
    """
    symptoms = symptoms or []
    medical_history = medical_history or []
    bundle = _load_bundle()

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

    result = {
        "risk_level": classes[ensemble_idx],
        "confidence": round(float(ensemble_proba[ensemble_idx]), 4),
        "probabilities": {c: round(float(p), 4) for c, p in zip(classes, ensemble_proba)},
        "model_agreement": bool(dt_idx == rf_idx),
        "decision_tree": {
            "risk_level": classes[dt_idx],
            "confidence": round(float(dt_proba[dt_idx]), 4),
            "probabilities": {c: round(float(p), 4) for c, p in zip(classes, dt_proba)},
        },
        "random_forest": {
            "risk_level": classes[rf_idx],
            "confidence": round(float(rf_proba[rf_idx]), 4),
            "probabilities": {c: round(float(p), 4) for c, p in zip(classes, rf_proba)},
        },
        "input": {
            "age": age,
            "gender": gender,
            "temperature_c": temperature_c,
            "pulse_bpm": pulse_bpm,
            "spo2_pct": spo2_pct,
            "bp_systolic": bp_systolic,
            "bp_diastolic": bp_diastolic,
            "pain_level": pain_level,
            "symptoms": symptoms,
            "medical_history": medical_history,
        },
    }
    return result


DEMO_CASES = [
    dict(
        age=62, gender="Female", temperature_c=37.8, pulse_bpm=112, spo2_pct=91,
        symptoms=["chest_pain", "breathlessness"],
        bp_systolic=168, bp_diastolic=102, pain_level=8,
        medical_history=["heart_disease", "hypertension"],
    ),
    dict(
        age=8, gender="Male", temperature_c=39.4, pulse_bpm=118, spo2_pct=96,
        symptoms=["fever", "persistent_cough"],
        bp_systolic=110, bp_diastolic=70, pain_level=3,
        medical_history=[],
    ),
    dict(
        age=29, gender="Female", temperature_c=36.9, pulse_bpm=76, spo2_pct=98,
        symptoms=[],
        bp_systolic=114, bp_diastolic=74, pain_level=0,
        medical_history=[],
    ),
    dict(
        age=3, gender="Female", temperature_c=38.9, pulse_bpm=140, spo2_pct=89,
        symptoms=["dehydration", "lethargy", "vomiting"],
        bp_systolic=88, bp_diastolic=56, pain_level=5,
        medical_history=[],
    ),
]


def _run_demo():
    for i, case in enumerate(DEMO_CASES, start=1):
        result = predict_risk(**case)
        print(f"\nCase {i}: {case}")
        print(json.dumps(result, indent=2))


def _parse_args():
    parser = argparse.ArgumentParser(description="RuralCare AI triage risk prediction")
    parser.add_argument("--age", type=int)
    parser.add_argument("--gender", type=str, default="Other", choices=["Male", "Female", "Other"])
    parser.add_argument("--temperature", type=float, dest="temperature_c")
    parser.add_argument("--pulse", type=int, dest="pulse_bpm")
    parser.add_argument("--spo2", type=int, dest="spo2_pct")
    parser.add_argument("--bp-systolic", type=int, dest="bp_systolic", default=118)
    parser.add_argument("--bp-diastolic", type=int, dest="bp_diastolic", default=76)
    parser.add_argument("--pain", type=int, dest="pain_level", default=0)
    parser.add_argument("--history", nargs="*", dest="medical_history", default=[])
    parser.add_argument("--symptoms", nargs="*", default=[])
    parser.add_argument("--demo", action="store_true", help="Run built-in example cases instead of custom input")
    return parser.parse_args()


def main():
    args = _parse_args()
    if args.demo or args.age is None:
        _run_demo()
        return

    result = predict_risk(
        age=args.age,
        gender=args.gender,
        temperature_c=args.temperature_c,
        pulse_bpm=args.pulse_bpm,
        spo2_pct=args.spo2_pct,
        symptoms=args.symptoms,
        bp_systolic=args.bp_systolic,
        bp_diastolic=args.bp_diastolic,
        pain_level=args.pain_level,
        medical_history=args.medical_history,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
