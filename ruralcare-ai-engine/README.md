# RuralCare AI — Triage Risk ML Engine

A standalone, offline-trainable machine learning engine that predicts a
patient's triage risk level — **stable / moderate / critical** — from
vitals and symptoms, using **Decision Tree** and **Random Forest**
classifiers combined into a soft-voting ensemble. No external AI APIs are
used anywhere in this engine; every prediction comes from models trained
on-disk with scikit-learn.

## Folder structure

```
ruralcare-ai-engine/
├── data/
│   └── patient_dataset.csv       # generated synthetic training data (4000 rows)
├── models/
│   ├── model_bundle.joblib        # DT + RF + metadata, used by predict.py
│   ├── decision_tree_model.joblib  # standalone DT model
│   └── random_forest_model.joblib  # standalone RF model
├── reports/
│   └── evaluation_report.txt      # accuracy/precision/recall/F1/AUC/confusion matrix
├── src/
│   ├── generate_dataset.py         # builds data/patient_dataset.csv
│   ├── feature_engineering.py      # symptom encoding + derived features (shared by train/predict)
│   ├── train.py                    # trains DT + RF, saves models, triggers evaluation
│   ├── evaluate.py                 # metrics/report generation (importable + standalone CLI)
│   └── predict.py                  # loads saved models, predicts risk + confidence
└── requirements.txt
```

## Setup

```bash
cd ruralcare-ai-engine
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Workflow

### 1. Generate the dataset

```bash
python src/generate_dataset.py
```

Produces `data/patient_dataset.csv` — 4,000 synthetic rural patient
records (age, gender, village, temperature, pulse, SpO₂, a semicolon-
separated symptom list, and a `risk_level` label).

Records aren't sampled independently — each one is built from a hidden
"true severity," which drives *distributions* of vitals and
*probabilities* of symptoms, the same way real vitals/symptoms correlate
with how sick a patient actually is. On top of that, **~7% of labels are
randomly flipped to a neighboring class** to simulate real-world
diagnostic ambiguity. This matters: without that noise, classes would be
perfectly separable and any model would score ~100%, which wouldn't
resemble — or behave like — a real clinical dataset. With it, the
evaluation report shows realistic, imperfect numbers (~87-94% depending
on model/metric), and the Random Forest's feature importances are spread
across many features rather than one trivial split.

### 2. Feature engineering (`src/feature_engineering.py`)

Raw records are turned into a 37-column numeric feature matrix:

| Group | Examples |
|---|---|
| Raw vitals | `age`, `temperature_c`, `pulse_bpm`, `spo2_pct` |
| **Symptom encoding** | one binary column per symptom (`symptom_chest_pain`, `symptom_fever`, ...) — **multi-hot**, since a patient can have several symptoms at once |
| Demographics | one-hot `gender_*`, one-hot `age_bucket_*` (infant/child/adult/elderly) |
| Derived clinical flags | `flag_fever`, `flag_hypoxia`, `flag_tachycardia`, `flag_severe_hypoxia`, ... — simple threshold booleans that help tree splits |
| Composite signal | `composite_risk_signal` — one hand-crafted continuous feature blending vitals-distance-from-normal with symptom severity; one signal among 37, not a proxy for the label |
| Counts | `symptom_count`, `critical_symptom_count` |

`village` is deliberately **excluded** from the feature set — using a
patient's village to predict medical risk would encode geography as a
proxy for risk with no clinical basis, exactly the kind of spurious
correlation a triage model shouldn't learn.

This module is imported by both `train.py` and `predict.py`, so training
and inference always use the *identical* encoding logic — the single most
common source of silent bugs in ML pipelines is encoding drift between
train and serve.

### 3. Train (`src/train.py`)

```bash
python src/train.py
```

1. Loads the dataset and engineers features.
2. Stratified 80/20 train/test split (`random_state=42`), so all three
   classes are represented proportionally in both sets despite the class
   imbalance (~53% stable / 33% moderate / 14% critical).
3. Trains a **Decision Tree** (`max_depth=8`, `class_weight="balanced"`)
   — a single interpretable tree, useful as a readable baseline.
4. Trains a **Random Forest** (300 trees, `max_depth=12`,
   `class_weight="balanced"`) — generally more accurate and less prone to
   overfitting than the lone tree.
5. Builds a **soft-voting ensemble**: `0.35 × DT probabilities + 0.65 ×
   RF probabilities`, then takes the argmax as the final class.
6. Saves everything needed for inference into
   `models/model_bundle.joblib` via **joblib** — both models, the
   ensemble weights, the exact 37-column feature order, and class
   labels — plus each model standalone.
7. Calls `evaluate.py` to write a full report to
   `reports/evaluation_report.txt`.

### 4. Evaluate (`src/evaluate.py`)

Run any time to regenerate the report from the saved models without
retraining (it reconstructs the identical stratified split from the
bundle's stored `random_state`/`test_size`):

```bash
python src/evaluate.py
```

Reports, per model (Decision Tree / Random Forest / Ensemble):
- Accuracy, macro/weighted precision, recall, F1
- ROC-AUC (macro, one-vs-rest) — uses **probability predictions**, not just hard labels
- Full `classification_report` (per-class precision/recall/F1)
- Confusion matrix
- Random Forest's top-15 feature importances
- Train-vs-test accuracy (an overfitting sanity check)

Current results on the generated dataset (see `reports/evaluation_report.txt`
for the full, exact numbers):

| Model | Accuracy | Macro F1 | ROC-AUC (macro) |
|---|---|---|---|
| Decision Tree | ~0.87 | ~0.85 | ~0.92 |
| Random Forest | ~0.90 | ~0.89 | ~0.94 |
| Ensemble | ~0.89 | ~0.87 | ~0.94 |

The top feature by importance is the composite risk signal, followed by
symptom count, critical-symptom count, and the raw vitals — i.e. the
model is learning from a spread of signals, not memorizing one column.

### 5. Predict (`src/predict.py`)

```bash
python src/predict.py --demo
```

or with a real record:

```bash
python src/predict.py --age 62 --gender Female --temperature 37.8 \
    --pulse 112 --spo2 91 --symptoms chest_pain breathlessness
```

or as a library:

```python
from predict import predict_risk

result = predict_risk(
    age=62, gender="Female", temperature_c=37.8,
    pulse_bpm=112, spo2_pct=91,
    symptoms=["chest_pain", "breathlessness"],
)
print(result["risk_level"])   # "critical"
print(result["confidence"])   # e.g. 0.51 — ensemble's probability for that class
```

Returns:

```json
{
  "risk_level": "critical",
  "confidence": 0.5107,
  "probabilities": {"critical": 0.5107, "moderate": 0.4622, "stable": 0.0271},
  "model_agreement": false,
  "decision_tree": {"risk_level": "critical", "confidence": 0.741, "probabilities": {...}},
  "random_forest": {"risk_level": "moderate", "confidence": 0.5716, "probabilities": {...}},
  "input": {...}
}
```

- **`risk_level`** — the ensemble's predicted class.
- **`confidence`** — the ensemble's probability mass on that predicted
  class (from `predict_proba`, not a hand-picked number).
- **`probabilities`** — the full 3-class probability distribution.
- **`model_agreement`** — whether Decision Tree and Random Forest reached
  the same conclusion independently; a useful trust signal when they
  disagree, as in the case above (a genuinely ambiguous, borderline
  presentation — high heart rate and low SpO₂ with critical symptoms, but
  not overwhelmingly so).

## Design choice: this engine is pure ML, no hard-coded overrides

This is intentional and different from a rule-engine layer: the point
here is that Decision Tree and Random Forest are **actually learning**
the stable/moderate/critical pattern from data (hence the honest ~87-94%
numbers, not a rigged 100%). A safety-rule layer (e.g. "SpO₂ < 90% always
forces Critical regardless of model confidence") is a legitimate and
often necessary addition in a real clinical deployment, but it's a
separate, explicit component that should sit *on top of* — and be
clearly distinguished from — the model's own prediction, not blended into
it silently. Combine them by calling `predict_risk()` first and then
applying your own override rules to its output if you need that
behavior.

## Retraining with new data

Replace `data/patient_dataset.csv` with real (properly de-identified,
consented) patient data using the same columns (`age`, `gender`,
`temperature_c`, `pulse_bpm`, `spo2_pct`, `symptoms` as a semicolon-
separated string, `risk_level`), then just re-run:

```bash
python src/train.py
```

Everything downstream (evaluation report, saved models, `predict.py`)
picks up the new model automatically — no code changes needed unless you
add new symptom types (in which case, add them to `SYMPTOM_VOCAB` in
`feature_engineering.py`).
