"""
train.py
--------
Trains the RuralCare AI triage risk model.

Workflow
--------
1. Load the raw dataset (data/patient_dataset.csv).
2. Engineer features via feature_engineering.engineer_dataframe().
3. Stratified train/test split (80/20), so all three risk classes are
   represented proportionally in both sets despite their imbalance.
4. Train a Decision Tree (a single interpretable tree — useful as a
   readable baseline and for sanity-checking feature splits) and a
   Random Forest (an ensemble of many trees — generally more accurate
   and less prone to overfitting than a lone tree).
5. Evaluate both individually, then build a soft-voting ensemble that
   averages their predicted class probabilities (Random Forest weighted
   higher, since it's the stronger model) and evaluate that too.
6. Persist everything needed for inference — both models, the ensemble
   weights, the exact feature column order, and label metadata — into a
   single joblib bundle at models/model_bundle.joblib, so predict.py
   never has to guess at how the model was trained.
7. Write a full evaluation report to reports/evaluation_report.txt via
   evaluate.py, so training and evaluation always stay in sync.

Run:
    python src/train.py
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from evaluate import build_evaluation_report
from feature_engineering import engineer_dataframe, feature_columns

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "patient_dataset.csv"
MODEL_BUNDLE_PATH = BASE_DIR / "models" / "model_bundle.joblib"
DT_PATH = BASE_DIR / "models" / "decision_tree_model.joblib"
RF_PATH = BASE_DIR / "models" / "random_forest_model.joblib"

RANDOM_STATE = 42
TEST_SIZE = 0.2
CLASS_ORDER = ["stable", "moderate", "critical"]

# Ensemble blend weights for soft voting between the two models' predicted
# probabilities. Random Forest is weighted higher since ensembles of trees
# generalize better than a single tree in nearly all cases.
ENSEMBLE_WEIGHTS = {"decision_tree": 0.35, "random_forest": 0.65}


def load_and_engineer():
    raw_df = pd.read_csv(DATA_PATH)
    X = engineer_dataframe(raw_df)
    y = raw_df["risk_level"]
    return X, y, raw_df


def train_models(X_train: pd.DataFrame, y_train: pd.Series):
    decision_tree = DecisionTreeClassifier(
        max_depth=8,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    decision_tree.fit(X_train, y_train)

    random_forest = RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    random_forest.fit(X_train, y_train)

    return decision_tree, random_forest


def ensemble_predict_proba(dt_model, rf_model, X: pd.DataFrame) -> np.ndarray:
    """Soft-voting: weighted average of each model's class probabilities.
    Both models expose classes_ in the same order (they're fit on the same
    y), so probability columns line up without extra reindexing."""
    dt_proba = dt_model.predict_proba(X)
    rf_proba = rf_model.predict_proba(X)
    return ENSEMBLE_WEIGHTS["decision_tree"] * dt_proba + ENSEMBLE_WEIGHTS["random_forest"] * rf_proba


def main():
    print("1/5 Loading dataset and engineering features...")
    X, y, raw_df = load_and_engineer()
    print(f"    {len(X)} rows, {X.shape[1]} engineered features")
    print(f"    class balance:\n{y.value_counts(normalize=True).round(3).to_string()}")

    print("2/5 Splitting train/test (stratified 80/20)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    print("3/5 Training Decision Tree and Random Forest...")
    decision_tree, random_forest = train_models(X_train, y_train)

    print("4/5 Saving model bundle with joblib...")
    MODEL_BUNDLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "decision_tree": decision_tree,
        "random_forest": random_forest,
        "feature_columns": feature_columns(),
        "class_labels": CLASS_ORDER,
        "ensemble_weights": ENSEMBLE_WEIGHTS,
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
    }
    joblib.dump(bundle, MODEL_BUNDLE_PATH)
    # Also save each model standalone, in case a caller only wants one of
    # them rather than the full bundle.
    joblib.dump(decision_tree, DT_PATH)
    joblib.dump(random_forest, RF_PATH)
    print(f"    Saved -> {MODEL_BUNDLE_PATH}")
    print(f"    Saved -> {DT_PATH}")
    print(f"    Saved -> {RF_PATH}")

    print("5/5 Evaluating and writing report...")
    report_text = build_evaluation_report(
        decision_tree=decision_tree,
        random_forest=random_forest,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        class_order=CLASS_ORDER,
        ensemble_weights=ENSEMBLE_WEIGHTS,
    )
    report_path = BASE_DIR / "reports" / "evaluation_report.txt"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_text)
    print(f"    Saved -> {report_path}")
    print("\nDone. Run `python src/evaluate.py` any time to regenerate the report,")
    print("or `python src/predict.py` to try a live prediction.")


if __name__ == "__main__":
    main()
