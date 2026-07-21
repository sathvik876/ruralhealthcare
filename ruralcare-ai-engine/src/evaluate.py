"""
evaluate.py
-----------
Model evaluation utilities and a standalone CLI.

`build_evaluation_report(...)` is imported by train.py right after fitting,
so the report is always generated from the exact same train/test split
that produced the saved models.

This file can also be run standalone to *regenerate* the report from the
already-saved model bundle, without retraining, by reconstructing the same
stratified split (the bundle stores the random_state and test_size used,
so the split is reproducible):

    python src/evaluate.py
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from feature_engineering import engineer_dataframe

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "patient_dataset.csv"
MODEL_BUNDLE_PATH = BASE_DIR / "models" / "model_bundle.joblib"
REPORT_PATH = BASE_DIR / "reports" / "evaluation_report.txt"


def _ensemble_proba(dt_model, rf_model, X, weights: dict) -> np.ndarray:
    dt_proba = dt_model.predict_proba(X)
    rf_proba = rf_model.predict_proba(X)
    return weights["decision_tree"] * dt_proba + weights["random_forest"] * rf_proba


def _section(title: str) -> str:
    bar = "=" * len(title)
    return f"\n{title}\n{bar}\n"


def _model_metrics_block(name: str, y_true, y_pred, y_proba, proba_classes: list[str], class_order: list[str]) -> str:
    lines = [f"--- {name} ---"]
    lines.append(f"Accuracy:            {accuracy_score(y_true, y_pred):.4f}")
    lines.append(f"Precision (macro):   {precision_score(y_true, y_pred, average='macro', zero_division=0):.4f}")
    lines.append(f"Recall (macro):      {recall_score(y_true, y_pred, average='macro', zero_division=0):.4f}")
    lines.append(f"F1 score (macro):    {f1_score(y_true, y_pred, average='macro', zero_division=0):.4f}")
    lines.append(f"F1 score (weighted): {f1_score(y_true, y_pred, average='weighted', zero_division=0):.4f}")

    try:
        # IMPORTANT: proba_classes gives the actual column order of y_proba
        # (a model's classes_ is alphabetically sorted by sklearn, which is
        # NOT necessarily class_order). The binarized ground truth must use
        # that same column order or the AUC comes out meaningless.
        y_true_bin = pd.get_dummies(y_true).reindex(columns=proba_classes, fill_value=0).values
        auc = roc_auc_score(y_true_bin, y_proba, average="macro", multi_class="ovr")
        lines.append(f"ROC-AUC (macro, OvR):{auc:.4f}")
    except ValueError:
        lines.append("ROC-AUC (macro, OvR): not computable (a class was missing from y_true)")

    lines.append("")
    lines.append("Classification report:")
    lines.append(classification_report(y_true, y_pred, labels=class_order, zero_division=0))

    cm = confusion_matrix(y_true, y_pred, labels=class_order)
    lines.append("Confusion matrix (rows = actual, columns = predicted):")
    header = "               " + "  ".join(f"{c:>10}" for c in class_order)
    lines.append(header)
    for label, row in zip(class_order, cm):
        lines.append(f"{label:>13}  " + "  ".join(f"{v:>10d}" for v in row))

    return "\n".join(lines)


def build_evaluation_report(
    decision_tree,
    random_forest,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    class_order: list[str],
    ensemble_weights: dict,
) -> str:
    out = []
    out.append("RuralCare AI — Triage Risk Model Evaluation Report")
    out.append(f"Train rows: {len(X_train)}   Test rows: {len(X_test)}   Features: {X_train.shape[1]}")
    out.append(f"Test-set class balance:\n{y_test.value_counts(normalize=True).round(3).to_string()}")

    out.append(_section("Decision Tree"))
    dt_pred = decision_tree.predict(X_test)
    dt_proba = decision_tree.predict_proba(X_test)
    out.append(
        _model_metrics_block(
            "Decision Tree (test set)", y_test, dt_pred, dt_proba, list(decision_tree.classes_), class_order
        )
    )

    out.append(_section("Random Forest"))
    rf_pred = random_forest.predict(X_test)
    rf_proba = random_forest.predict_proba(X_test)
    out.append(
        _model_metrics_block(
            "Random Forest (test set)", y_test, rf_pred, rf_proba, list(random_forest.classes_), class_order
        )
    )

    out.append(_section("Ensemble (soft-voting: %.0f%% Decision Tree + %.0f%% Random Forest)" % (
        ensemble_weights["decision_tree"] * 100, ensemble_weights["random_forest"] * 100
    )))
    ens_proba = _ensemble_proba(decision_tree, random_forest, X_test, ensemble_weights)
    class_index = {c: i for i, c in enumerate(random_forest.classes_)}
    ens_pred_idx = np.argmax(ens_proba, axis=1)
    inv_index = {i: c for c, i in class_index.items()}
    ens_pred = pd.Series([inv_index[i] for i in ens_pred_idx], index=y_test.index)
    out.append(
        _model_metrics_block(
            "Ensemble (test set)", y_test, ens_pred, ens_proba, list(random_forest.classes_), class_order
        )
    )

    out.append(_section("Random Forest feature importances (top 15)"))
    importances = pd.Series(random_forest.feature_importances_, index=X_train.columns)
    top = importances.sort_values(ascending=False).head(15)
    out.append(top.round(4).to_string())

    out.append(_section("Overfitting check (train vs test accuracy)"))
    out.append(f"Decision Tree  — train: {decision_tree.score(X_train, y_train):.4f}  test: {decision_tree.score(X_test, y_test):.4f}")
    out.append(f"Random Forest  — train: {random_forest.score(X_train, y_train):.4f}  test: {random_forest.score(X_test, y_test):.4f}")

    return "\n".join(out) + "\n"


def main():
    """Standalone regeneration from the saved bundle, without retraining."""
    if not MODEL_BUNDLE_PATH.exists():
        raise SystemExit(f"No saved model bundle at {MODEL_BUNDLE_PATH}. Run `python src/train.py` first.")

    bundle = joblib.load(MODEL_BUNDLE_PATH)
    raw_df = pd.read_csv(DATA_PATH)
    X = engineer_dataframe(raw_df)
    y = raw_df["risk_level"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=bundle["test_size"],
        random_state=bundle["random_state"],
        stratify=y,
    )

    report_text = build_evaluation_report(
        decision_tree=bundle["decision_tree"],
        random_forest=bundle["random_forest"],
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        class_order=bundle["class_labels"],
        ensemble_weights=bundle["ensemble_weights"],
    )
    print(report_text)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report_text)
    print(f"Saved -> {REPORT_PATH}")


if __name__ == "__main__":
    main()
