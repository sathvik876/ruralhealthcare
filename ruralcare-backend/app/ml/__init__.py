"""
app.ml — the trained machine-learning triage engine, wired into the API.

This package intentionally has no dependency on FastAPI, SQLAlchemy, or
Pydantic — it's pure model-loading + feature-engineering + inference, so
it can be unit-tested or reused (e.g. from a batch script) independent of
the web layer. `app/api/v1/endpoints/ml_predictions.py` is the only place
that connects it to the API.
"""
