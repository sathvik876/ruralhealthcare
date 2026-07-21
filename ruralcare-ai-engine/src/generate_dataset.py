"""
generate_dataset.py
--------------------
Generates a synthetic-but-clinically-plausible rural patient dataset used
to train the RuralCare AI triage risk model.

Design notes
------------
Records are NOT sampled independently at random. Each record is built from
a hidden "true severity" (0=stable, 1=moderate, 2=critical) that drives the
*distributions* of vitals and the *probabilities* of symptoms — mirroring
how real vitals/symptoms correlate with how sick a patient actually is.

On top of that, ~7% of final labels are randomly flipped to a neighboring
severity class ("label noise"). This matters: without it, the classes
would be perfectly separable and any model would hit ~100% accuracy,
which would not look like (or behave like) a real clinical dataset. With
noise injected, Decision Tree / Random Forest have to genuinely learn
generalizable patterns rather than memorize a trivial threshold, and the
evaluation numbers in reports/evaluation_report.txt reflect that.

Run directly:
    python src/generate_dataset.py
Produces:
    data/patient_dataset.csv
"""
import random
from pathlib import Path

import numpy as np
import pandas as pd

RANDOM_SEED = 42
N_SAMPLES = 4000
OUTPUT_PATH = Path(__file__).resolve().parent.parent / "data" / "patient_dataset.csv"

VILLAGES = ["Kondapur", "Shamirpet", "Medchal", "Ibrahimpatnam", "Gajwel"]
GENDERS = ["Male", "Female", "Other"]

# Fixed symptom vocabulary. Kept identical here and in feature_engineering.py
# so encoding is always consistent between dataset generation, training, and
# prediction.
ALL_SYMPTOMS = [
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

# Symptoms that are much more likely to appear as severity increases.
CRITICAL_LEANING_SYMPTOMS = {"chest_pain", "breathlessness", "seizure", "unconscious", "severe_bleeding"}
MODERATE_LEANING_SYMPTOMS = {"fever", "high_fever", "vomiting", "diarrhea", "dehydration", "persistent_cough", "dizziness", "lethargy", "abdominal_pain"}
MILD_LEANING_SYMPTOMS = {"joint_pain", "rash"}

SEVERITY_LABELS = {0: "stable", 1: "moderate", 2: "critical"}

MEDICAL_HISTORY_VOCAB = [
    "diabetes",
    "hypertension",
    "heart_disease",
    "asthma_or_copd",
    "kidney_disease",
    "pregnancy",
]


def _sample_blood_pressure(severity: int, rng: np.random.Generator) -> tuple[int, int]:
    """Systolic/diastolic mmHg, conditioned on severity with overlap between
    classes (a shock-like low BP or a hypertensive-crisis high BP both push
    toward critical; normal-ish BP is common across all three classes)."""
    if severity == 0:
        systolic = rng.normal(118, 10)
        diastolic = rng.normal(76, 7)
    elif severity == 1:
        systolic = rng.normal(132, 16)
        diastolic = rng.normal(84, 10)
    else:
        # Critical patients are bimodal: hypertensive crisis OR hypotensive shock.
        if rng.random() < 0.55:
            systolic = rng.normal(172, 18)
            diastolic = rng.normal(104, 12)
        else:
            systolic = rng.normal(84, 12)
            diastolic = rng.normal(54, 9)

    systolic = int(np.clip(systolic, 70, 220))
    diastolic = int(np.clip(diastolic, 40, 140))
    # Keep diastolic sane relative to systolic
    diastolic = min(diastolic, systolic - 10)
    return systolic, diastolic


def _sample_medical_history(rng: np.random.Generator) -> list[str]:
    """Chronic conditions are sampled mostly independent of current severity
    (you can have diabetes and still show up stable today) but do make
    critical presentations somewhat more likely at the population level,
    which is realistic — comorbidities are a risk multiplier, not a cause."""
    active = []
    for condition in MEDICAL_HISTORY_VOCAB:
        base_p = {
            "diabetes": 0.14,
            "hypertension": 0.18,
            "heart_disease": 0.07,
            "asthma_or_copd": 0.09,
            "kidney_disease": 0.04,
            "pregnancy": 0.05,
        }[condition]
        if rng.random() < base_p:
            active.append(condition)
    return active


def _sample_pain_level(severity: int, rng: np.random.Generator) -> int:
    """Self-reported pain, 0-10 (NRS scale). Correlated with severity but
    noisy — pain is subjective and not every critical case is painful
    (e.g. silent hypoxia), and some stable patients report high pain from
    non-emergent causes (e.g. old joint injuries)."""
    if severity == 0:
        pain = rng.normal(2.0, 2.0)
    elif severity == 1:
        pain = rng.normal(4.5, 2.2)
    else:
        pain = rng.normal(6.5, 2.5)
    return int(np.clip(round(pain), 0, 10))


def _sample_age(rng: np.random.Generator) -> int:
    # Rural population skews toward children/working-age adults with a
    # meaningful elderly tail — roughly modeled, not census-accurate.
    bucket = rng.choice(["infant", "child", "adult", "elderly"], p=[0.08, 0.17, 0.50, 0.25])
    if bucket == "infant":
        return int(rng.integers(0, 5))
    if bucket == "child":
        return int(rng.integers(5, 13))
    if bucket == "adult":
        return int(rng.integers(13, 60))
    return int(rng.integers(60, 95))


def _sample_vitals(severity: int, rng: np.random.Generator) -> tuple[float, int, int]:
    """Vitals are drawn from severity-conditioned distributions with overlap
    between classes, since real vitals don't cleanly separate patients."""
    if severity == 0:  # stable
        temperature = rng.normal(37.0, 0.5)
        pulse = rng.normal(78, 10)
        spo2 = rng.normal(97.5, 1.3)
    elif severity == 1:  # moderate
        temperature = rng.normal(38.4, 0.8)
        pulse = rng.normal(98, 14)
        spo2 = rng.normal(94.5, 2.0)
    else:  # critical
        temperature = rng.normal(39.3, 1.3)
        pulse = rng.normal(122, 20)
        spo2 = rng.normal(88.5, 4.5)

    temperature = float(np.clip(temperature, 34.5, 42.0))
    pulse = int(np.clip(pulse, 35, 200))
    spo2 = int(np.clip(spo2, 55, 100))
    return round(temperature, 1), pulse, spo2


def _sample_symptoms(severity: int, rng: np.random.Generator) -> list[str]:
    active = []
    for symptom in ALL_SYMPTOMS:
        if symptom in CRITICAL_LEANING_SYMPTOMS:
            p = {0: 0.02, 1: 0.12, 2: 0.55}[severity]
        elif symptom in MODERATE_LEANING_SYMPTOMS:
            p = {0: 0.06, 1: 0.42, 2: 0.38}[severity]
        else:  # mild-leaning symptoms, roughly severity-independent
            p = {0: 0.10, 1: 0.10, 2: 0.06}[severity]
        if rng.random() < p:
            active.append(symptom)
    return active


def _true_severity(rng: np.random.Generator) -> int:
    # Most rural intake visits are routine; critical cases are the minority
    # tail, which matches real triage distributions.
    return int(rng.choice([0, 1, 2], p=[0.55, 0.30, 0.15]))


def _apply_label_noise(severity: int, rng: np.random.Generator, noise_rate: float = 0.07) -> int:
    if rng.random() >= noise_rate:
        return severity
    # Flip to a neighboring class only — a stable patient mislabeled as
    # critical (or vice-versa) is a rarer kind of error than an off-by-one
    # borderline call, so we model noise that way.
    if severity == 0:
        return 1
    if severity == 2:
        return 1
    return int(rng.choice([0, 2]))


def _apply_comorbidity_bump(severity: int, medical_history: list[str], rng: np.random.Generator) -> int:
    """Comorbidities act as a modest risk multiplier: they can push a
    moderate presentation into critical somewhat more often, but they don't
    single-handedly cause criticality (matching how heart disease/kidney
    disease raise real-world risk without being deterministic)."""
    if severity != 1:
        return severity
    bump_p = 0.0
    if "heart_disease" in medical_history:
        bump_p += 0.22
    if "kidney_disease" in medical_history:
        bump_p += 0.12
    if "asthma_or_copd" in medical_history:
        bump_p += 0.10
    if rng.random() < bump_p:
        return 2
    return severity


def generate(n_samples: int = N_SAMPLES, seed: int = RANDOM_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    py_random = random.Random(seed)

    rows = []
    for i in range(n_samples):
        medical_history = _sample_medical_history(rng)
        severity = _true_severity(rng)
        severity = _apply_comorbidity_bump(severity, medical_history, rng)

        age = _sample_age(rng)
        gender = py_random.choice(GENDERS)
        village = py_random.choice(VILLAGES)
        temperature_c, pulse_bpm, spo2_pct = _sample_vitals(severity, rng)
        bp_systolic, bp_diastolic = _sample_blood_pressure(severity, rng)
        pain_level = _sample_pain_level(severity, rng)
        symptoms = _sample_symptoms(severity, rng)

        final_severity = _apply_label_noise(severity, rng)
        risk_level = SEVERITY_LABELS[final_severity]

        rows.append(
            {
                "patient_id": f"SYN-{i + 1:05d}",
                "age": age,
                "gender": gender,
                "village": village,
                "temperature_c": temperature_c,
                "pulse_bpm": pulse_bpm,
                "spo2_pct": spo2_pct,
                "bp_systolic": bp_systolic,
                "bp_diastolic": bp_diastolic,
                "pain_level": pain_level,
                "symptoms": ";".join(symptoms),
                "medical_history": ";".join(medical_history),
                "risk_level": risk_level,
            }
        )

    return pd.DataFrame(rows)


def main():
    df = generate()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Generated {len(df)} rows -> {OUTPUT_PATH}")
    print(df["risk_level"].value_counts(normalize=True).rename("proportion"))


if __name__ == "__main__":
    main()
