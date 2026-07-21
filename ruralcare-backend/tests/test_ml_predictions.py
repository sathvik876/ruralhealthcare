def test_ml_health_requires_auth(client):
    resp = client.get("/api/v1/ml/health")
    assert resp.status_code == 401


def test_ml_health_with_auth(client, auth_headers):
    resp = client.get("/api/v1/ml/health", headers=auth_headers)
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "loaded"
    assert set(body["class_labels"]) == {"stable", "moderate", "critical"}


def test_ml_predict_critical_case(client, auth_headers):
    payload = {
        "age": 62,
        "gender": "Female",
        "symptoms": ["chest pain", "breathlessness"],
        "temperature_c": 37.8,
        "blood_pressure": {"systolic": 168, "diastolic": 102},
        "heart_rate_bpm": 112,
        "medical_history": ["heart disease", "hypertension"],
        "pain_level": 8,
        "spo2_pct": 91,
    }
    resp = client.post("/api/v1/ml/predict", json=payload, headers=auth_headers)
    assert resp.status_code == 201
    body = resp.json()

    assert body["risk_level"] == "critical"
    assert 0.0 <= body["confidence"] <= 1.0
    assert "reason" in body and len(body["reason"]) > 0
    assert "first_aid" in body and len(body["first_aid"]) > 0
    assert "referral_advice" in body and len(body["referral_advice"]) > 0
    assert "108" in body["referral_advice"]  # emergency referral for a critical case


def test_ml_predict_stable_case(client, auth_headers):
    payload = {
        "age": 29,
        "gender": "Female",
        "symptoms": [],
        "temperature_c": 36.9,
        "blood_pressure": {"systolic": 114, "diastolic": 74},
        "heart_rate_bpm": 76,
        "medical_history": [],
        "pain_level": 0,
    }
    resp = client.post("/api/v1/ml/predict", json=payload, headers=auth_headers)
    assert resp.status_code == 201
    assert resp.json()["risk_level"] == "stable"


def test_ml_predict_invalid_blood_pressure_rejected(client, auth_headers):
    payload = {
        "age": 40,
        "gender": "Male",
        "symptoms": [],
        "temperature_c": 37.0,
        "blood_pressure": {"systolic": 100, "diastolic": 110},  # diastolic >= systolic, invalid
        "heart_rate_bpm": 80,
        "medical_history": [],
        "pain_level": 0,
    }
    resp = client.post("/api/v1/ml/predict", json=payload, headers=auth_headers)
    assert resp.status_code == 422


def test_ml_predict_persists_and_is_listable(client, auth_headers):
    payload = {
        "age": 8,
        "gender": "Male",
        "symptoms": ["fever", "persistent cough"],
        "temperature_c": 39.4,
        "blood_pressure": {"systolic": 110, "diastolic": 70},
        "heart_rate_bpm": 118,
        "medical_history": [],
        "pain_level": 3,
    }
    create_resp = client.post("/api/v1/ml/predict", json=payload, headers=auth_headers)
    assert create_resp.status_code == 201
    prediction_id = create_resp.json()["id"]

    get_resp = client.get(f"/api/v1/ml/predictions/{prediction_id}", headers=auth_headers)
    assert get_resp.status_code == 200
    assert get_resp.json()["id"] == prediction_id

    list_resp = client.get("/api/v1/ml/predictions", headers=auth_headers)
    assert list_resp.status_code == 200
    assert list_resp.json()["total"] >= 1


def test_ml_predict_linked_to_patient(client, auth_headers):
    patient_resp = client.post(
        "/api/v1/patients",
        json={"name": "Lakshmi Bai", "age": 70, "gender": "Female", "village": "Gajwel"},
        headers=auth_headers,
    )
    patient_id = patient_resp.json()["id"]

    payload = {
        "patient_id": patient_id,
        "age": 70,
        "gender": "Female",
        "symptoms": ["dizziness"],
        "temperature_c": 37.1,
        "blood_pressure": {"systolic": 128, "diastolic": 82},
        "heart_rate_bpm": 88,
        "medical_history": ["hypertension"],
        "pain_level": 2,
    }
    resp = client.post("/api/v1/ml/predict", json=payload, headers=auth_headers)
    assert resp.status_code == 201
    assert resp.json()["patient_id"] == patient_id

    list_resp = client.get(f"/api/v1/ml/predictions?patient_id={patient_id}", headers=auth_headers)
    assert list_resp.status_code == 200
    assert list_resp.json()["total"] == 1
