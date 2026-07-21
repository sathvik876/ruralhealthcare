"""
Import all models here so that `Base.metadata.create_all()` (called from
db.init_db) is aware of every table. This module is intentionally only
imported for its side effects.
"""
from app.db.base_class import Base  # noqa: F401
from app.models.user import User  # noqa: F401
from app.models.patient import Patient  # noqa: F401
from app.models.prediction import Prediction  # noqa: F401
from app.models.ml_prediction import MLPrediction  # noqa: F401
