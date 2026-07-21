# RuralCare AI — Backend API

FastAPI backend for the RuralCare AI frontend (patient intake, offline-first
hybrid rule-engine + ML triage assessment, and analytics dashboards for
rural health workers).

## Stack

- **FastAPI** — web framework / routing / OpenAPI docs
- **SQLAlchemy 2.0** — ORM
- **SQLite** — database (file-based, zero external setup)
- **Pydantic v2** — request/response validation and settings
- **python-jose** — JWT access + refresh tokens
- **passlib[bcrypt]** — password hashing
- **RotatingFileHandler** — logging to `logs/ruralcare.log` + console

## Folder structure

```
ruralcare-backend/
├── app/
│   ├── main.py                     # FastAPI app, CORS, startup, router mounting
│   ├── core/
│   │   ├── config.py                # Settings (env-driven)
│   │   ├── security.py               # Password hashing + JWT
│   │   └── logging_config.py         # Logging setup
│   ├── db/
│   │   ├── session.py                 # Engine + SessionLocal
│   │   ├── base_class.py              # Declarative Base
│   │   ├── base.py                    # Imports all models for metadata
│   │   └── init_db.py                 # create_all + seed first admin
│   ├── models/                      # SQLAlchemy ORM models
│   │   ├── user.py
│   │   ├── patient.py
│   │   └── prediction.py
│   ├── schemas/                     # Pydantic schemas
│   │   ├── token.py
│   │   ├── user.py
│   │   ├── patient.py
│   │   ├── prediction.py
│   │   └── analytics.py
│   ├── crud/                        # DB access functions
│   │   ├── crud_user.py
│   │   ├── crud_patient.py
│   │   └── crud_prediction.py
│   ├── services/
│   │   └── triage_engine.py           # Rule-engine + simulated ML classifier
│   ├── utils/
│   │   ├── exceptions.py              # Custom app exceptions
│   │   └── error_handlers.py          # Centralized JSON error responses
│   └── api/
│       ├── deps.py                    # DB/session/auth dependencies
│       └── v1/
│           ├── router.py              # Aggregates all endpoint routers
│           └── endpoints/
│               ├── auth.py
│               ├── users.py
│               ├── patients.py
│               ├── predictions.py
│               └── analytics.py
├── tests/                            # pytest smoke tests
│   ├── conftest.py
│   └── test_api.py
├── requirements.txt
├── requirements-dev.txt
├── .env.example
└── .gitignore
```

## Setup

```bash
cd ruralcare-backend
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env              # then edit SECRET_KEY etc.
```

Generate a real secret key instead of the placeholder:

```bash
python3 -c "import secrets; print(secrets.token_urlsafe(48))"
```

## Run

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc
- Health check: http://localhost:8000/health

On first startup, the SQLite file (`ruralcare.db`) and all tables are
created automatically, and a first admin account is seeded from the
`FIRST_ADMIN_EMAIL` / `FIRST_ADMIN_PASSWORD` values in `.env` **only if the
users table is empty**. Change that password immediately in a real
deployment.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -v
```

Tests run against an isolated in-memory SQLite database, never the dev
`ruralcare.db` file.

## Authentication flow

1. `POST /api/v1/auth/register` — create a worker/clinician/admin account.
2. `POST /api/v1/auth/login` — OAuth2 password flow (`username` = email).
   Returns `access_token` (short-lived) + `refresh_token` (7 days default).
3. Send `Authorization: Bearer <access_token>` on subsequent requests.
4. `POST /api/v1/auth/refresh` — exchange a refresh token for a new pair
   once the access token expires.

## API reference (all under `/api/v1`)

### Auth
| Method | Path | Description |
|---|---|---|
| POST | `/auth/register` | Register a new user |
| POST | `/auth/login` | Login, get JWT pair |
| POST | `/auth/refresh` | Refresh JWT pair |
| GET | `/auth/me` | Current user profile |

### Users (admin only, except `/users/me/profile`)
| Method | Path | Description |
|---|---|---|
| GET | `/users` | List users |
| GET | `/users/{id}` | Get a user |
| PATCH | `/users/{id}` | Update role/village/active status |
| GET | `/users/me/profile` | Own profile (any authenticated user) |

### Patients
| Method | Path | Description |
|---|---|---|
| POST | `/patients` | Create a patient intake record |
| GET | `/patients` | List patients (pagination, filter by `village`, `triage`, `search`) |
| GET | `/patients/{id}` | Get one patient |
| PUT | `/patients/{id}` | Update a patient |
| DELETE | `/patients/{id}` | Delete a patient |
| GET | `/patients/{id}/history` | Full AI-assessment history for a patient |

### AI Predictions (simulated rule-engine hybrid)
| Method | Path | Description |
|---|---|---|
| POST | `/predictions/assess` | Run the hybrid rule-engine + simulated-ML triage assessment |
| GET | `/predictions` | List assessments (pagination, filter by `patient_id`) |
| GET | `/predictions/{id}` | Get one assessment |
| POST | `/predictions/{id}/override` | Log a clinician override ("I disagree with this") |

### ML Risk Prediction (trained Decision Tree + Random Forest)
| Method | Path | Description |
|---|---|---|
| GET | `/ml/health` | Confirms the trained model bundle is loaded; reports class labels and feature count |
| POST | `/ml/predict` | Runs the trained model on a patient's vitals/symptoms/history; returns risk level, confidence, reason, first aid, and referral advice |
| GET | `/ml/predictions` | List past ML assessments (pagination, filter by `patient_id`) |
| GET | `/ml/predictions/{id}` | Get one past ML assessment |

**`POST /ml/predict` request body:**
```json
{
  "patient_id": null,
  "age": 62,
  "gender": "Female",
  "symptoms": ["chest pain", "breathlessness"],
  "temperature_c": 37.8,
  "blood_pressure": { "systolic": 168, "diastolic": 102 },
  "heart_rate_bpm": 112,
  "medical_history": ["heart disease", "hypertension"],
  "pain_level": 8,
  "spo2_pct": 91
}
```
`patient_id` and `spo2_pct` are optional (`spo2_pct` defaults to 98/normal if a
pulse oximeter reading isn't available — supply a real reading when you have
one for better accuracy). Free-text `symptoms`/`medical_history` entries like
`"chest pain"` are automatically normalized to `chest_pain` to match the
model's trained vocabulary.

**Response:**
```json
{
  "id": 1,
  "patient_id": null,
  "risk_level": "critical",
  "confidence": 0.7137,
  "reason": "The model assessed this case as CRITICAL risk primarily due to low blood oxygen (SpO2 below 94%), a fast heart rate (100 bpm or above), chest pain and breathlessness. Model confidence: 71%. Both the Decision Tree and Random Forest models independently agreed on this classification.",
  "first_aid": "1. Loosen tight clothing and help the patient into an upright or semi-upright position to ease breathing. 2. Have the patient sit upright in a comfortable position; do not let them exert themselves. 3. Do not leave the patient unattended. 4. Keep the patient still and as calm as possible; avoid unnecessary movement. 5. Do not give food, water, or oral medication if the patient is unconscious, seizing, or vomiting.",
  "referral_advice": "Emergency referral: call 108 (or your local emergency number) now and transport to the nearest PHC/hospital with ambulance/emergency services without delay. Do not wait for a scheduled appointment. Known cardiac history combined with this presentation warrants treating this as a possible acute cardiac event until ruled out.",
  "probabilities": { "critical": 0.7137, "moderate": 0.2695, "stable": 0.0168 },
  "model_agreement": true,
  "decision_tree_risk_level": "critical",
  "decision_tree_confidence": 0.8249,
  "random_forest_risk_level": "critical",
  "random_forest_confidence": 0.6538,
  "created_at": "2026-07-20T12:00:00Z"
}
```

### Analytics
| Method | Path | Description |
|---|---|---|
| GET | `/analytics/summary` | Dashboard stat-card counters |
| GET | `/analytics/triage-trend` | Daily critical/moderate/stable counts, last 7 days |
| GET | `/analytics/village-caseload` | Case counts per village |
| GET | `/analytics/triage-split` | Current triage proportions (donut chart data) |

## How the trained ML model is wired in (`app/ml/`)

This is separate from the rule-engine hybrid in `app/services/triage_engine.py`
(used by `/predictions/assess`) — that one is a deterministic, explainable
simulator built for the earlier feature. `app/ml/` is the **actual trained
Decision Tree + Random Forest** produced by
`ruralcare-ai-engine/src/train.py`, connected to the API as follows:

```
app/ml/
├── artifacts/
│   └── model_bundle.joblib     # copied from ruralcare-ai-engine/models/
├── feature_engineering.py       # byte-for-byte copy of the training-side module
├── model_loader.py               # loads + caches the joblib bundle
├── inference.py                  # predict_risk(): DT + RF + ensemble for one record
└── clinical_advisor.py            # turns the prediction into reason/first_aid/referral text
```

- **`model_loader.py`** loads `model_bundle.joblib` once at startup (see
  `app/main.py`'s lifespan hook) and caches it in memory. If the file is
  missing, `/ml/*` endpoints return a `503` rather than crashing the whole API.
- **`inference.py`** engineers features from the request (identical logic to
  training, via the copied `feature_engineering.py`) and runs the Decision
  Tree, Random Forest, and their soft-voting ensemble, returning class
  probabilities and a confidence score straight from `predict_proba` — not a
  made-up number.
- **`clinical_advisor.py`** is rule-based text generation (no external AI
  API) that explains *why* — by naming which specific clinical flags,
  symptoms, and comorbidities were present — and gives risk-appropriate first
  aid and referral guidance. It reads the model's output; it never changes it.

**To retrain and redeploy:** run `ruralcare-ai-engine/src/train.py`, then
copy the new `models/model_bundle.joblib` over
`app/ml/artifacts/model_bundle.joblib`. If you change what features the model
uses, copy the updated `ruralcare-ai-engine/src/feature_engineering.py` over
`app/ml/feature_engineering.py` too — the two must always match.

## How the AI assessment works

`app/services/triage_engine.py` implements the same "rule-engine + ML
hybrid" concept shown in the frontend's AI Assessment page:

- A deterministic, explainable **weighted-risk scorer** stands in for a
  trained ML model, producing a confidence score and a `stable` /
  `moderate` / `critical` class from vitals (temperature, pulse, SpO₂)
  and free-text/tag symptoms.
- A small set of **hard safety rules** (e.g. SpO₂ < 90%, temperature ≥
  40°C, chest pain + breathlessness) can force a `critical`
  classification regardless of the model's confidence — mirroring the
  "RULE ENGINE OVERRIDE TRIGGERED" banner in the UI.
- Clinicians can log a disagreement via `POST
  /predictions/{id}/override`, which is stored alongside the original
  AI output rather than replacing it, preserving a full audit trail.

Swapping in a real trained model later only requires changing
`triage_engine.assess()` — no API or schema changes needed.

## Error format

All errors — validation, not-found, auth, database, or unexpected — return
a consistent JSON shape:

```json
{ "error": true, "detail": "...", "status_code": 404 }
```

## Logging

All requests-driven events (registrations, logins, patient/prediction
CRUD, overrides) are logged to both stdout and `logs/ruralcare.log`
(rotating, 5MB × 5 backups) via `app/core/logging_config.py`.
