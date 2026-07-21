"""
model_loader.py
----------------
Loads the joblib model bundle produced by `ruralcare-ai-engine/src/train.py`
(Decision Tree, Random Forest, ensemble weights, and the exact feature
column order) and caches it in memory so the API doesn't hit disk on
every request.
"""
from pathlib import Path
from threading import Lock

import joblib

from app.core.logging_config import get_logger
from app.utils.exceptions import AppError

logger = get_logger(__name__)

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
MODEL_BUNDLE_PATH = ARTIFACTS_DIR / "model_bundle.joblib"

_bundle = None
_lock = Lock()


class ModelNotLoadedError(AppError):
    status_code = 503
    detail = "The ML risk prediction model is not available right now."


def get_model_bundle() -> dict:
    """Returns the cached model bundle, loading it from disk on first call.

    Bundle contents (see ruralcare-ai-engine/src/train.py):
      - decision_tree: fitted sklearn DecisionTreeClassifier
      - random_forest: fitted sklearn RandomForestClassifier
      - feature_columns: list[str], the exact training column order
      - class_labels: list[str], ["stable", "moderate", "critical"]
      - ensemble_weights: dict, soft-voting blend weights
    """
    global _bundle
    if _bundle is not None:
        return _bundle

    with _lock:
        if _bundle is None:
            if not MODEL_BUNDLE_PATH.exists():
                raise ModelNotLoadedError(
                    f"No trained model found at {MODEL_BUNDLE_PATH}. "
                    "Train it with ruralcare-ai-engine/src/train.py and copy "
                    "model_bundle.joblib into app/ml/artifacts/."
                )
            logger.info("Loading ML model bundle from %s", MODEL_BUNDLE_PATH)
            _bundle = joblib.load(MODEL_BUNDLE_PATH)
            logger.info(
                "Model bundle loaded: classes=%s, features=%d",
                _bundle["class_labels"],
                len(_bundle["feature_columns"]),
            )
    return _bundle


def reload_model_bundle() -> dict:
    """Forces a fresh load from disk — useful after replacing the .joblib
    file without restarting the whole process (e.g. in a long-running
    worker or a test that swaps in a different bundle)."""
    global _bundle
    with _lock:
        _bundle = None
    return get_model_bundle()
