def test_root_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "healthy"


def test_register_and_login(client):
    resp = client.post(
        "/api/v1/auth/register",
        json={
            "full_name": "Anitha Reddy",
            "email": "anitha@ruralcare.local",
            "password": "SecurePass1",
            "role": "asha_worker",
            "village": "Kondapur",
        },
    )
    assert resp.status_code == 201
    body = resp.json()
    assert body["email"] == "anitha@ruralcare.local"
    assert "password" not in body

    login_resp = client.post(
        "/api/v1/auth/login",
        data={"username": "anitha@ruralcare.local", "password": "SecurePass1"},
    )
    assert login_resp.status_code == 200
    assert "access_token" in login_resp.json()


def test_login_wrong_password_rejected(client):
    client.post(
        "/api/v1/auth/register",
        json={
            "full_name": "Deepak Chowdary",
            "email": "deepak@ruralcare.local",
            "password": "SecurePass1",
            "role": "cho",
        },
    )
    resp = client.post(
        "/api/v1/auth/login",
        data={"username": "deepak@ruralcare.local", "password": "WrongPass1"},
    )
    assert resp.status_code == 401


def test_patient_crud_flow(client, auth_headers):
    create_resp = client.post(
        "/api/v1/patients",
        json={
            "name": "Radha Devi",
            "age": 62,
            "gender": "Female",
            "village": "Kondapur",
            "phone": "+919812345621",
            "condition": "Chest pain, breathlessness",
        },
        headers=auth_headers,
    )
    assert create_resp.status_code == 201
    patient = create_resp.json()
    assert patient["display_id"].startswith("P-")

    get_resp = client.get(f"/api/v1/patients/{patient['id']}", headers=auth_headers)
    assert get_resp.status_code == 200

    update_resp = client.put(
        f"/api/v1/patients/{patient['id']}",
        json={"condition": "Stable post-treatment"},
        headers=auth_headers,
    )
    assert update_resp.status_code == 200
    assert update_resp.json()["condition"] == "Stable post-treatment"

    list_resp = client.get("/api/v1/patients", headers=auth_headers)
    assert list_resp.status_code == 200
    assert list_resp.json()["total"] >= 1


def test_prediction_rule_override_triggers_critical(client, auth_headers):
    create_resp = client.post(
        "/api/v1/patients",
        json={"name": "Sita Kumari", "age": 3, "gender": "Female", "village": "Medchal"},
        headers=auth_headers,
    )
    patient_id = create_resp.json()["id"]

    assess_resp = client.post(
        "/api/v1/predictions/assess",
        json={
            "patient_id": patient_id,
            "temperature_c": 37.8,
            "pulse_bpm": 112,
            "spo2_pct": 91,
            "symptoms_text": "chest pain and breathlessness",
        },
        headers=auth_headers,
    )
    assert assess_resp.status_code == 201
    result = assess_resp.json()
    assert result["final_triage"] == "critical"
    assert result["rule_override_triggered"] is True

    patient_resp = client.get(f"/api/v1/patients/{patient_id}", headers=auth_headers)
    assert patient_resp.json()["current_triage"] == "critical"


def test_prediction_requires_some_clinical_input(client, auth_headers):
    create_resp = client.post(
        "/api/v1/patients",
        json={"name": "Mohan Rao", "age": 71, "gender": "Male", "village": "Shamirpet"},
        headers=auth_headers,
    )
    patient_id = create_resp.json()["id"]

    resp = client.post(
        "/api/v1/predictions/assess",
        json={"patient_id": patient_id},
        headers=auth_headers,
    )
    assert resp.status_code == 422


def test_analytics_summary_requires_auth(client):
    resp = client.get("/api/v1/analytics/summary")
    assert resp.status_code == 401


def test_analytics_summary_with_auth(client, auth_headers):
    resp = client.get("/api/v1/analytics/summary", headers=auth_headers)
    assert resp.status_code == 200
    body = resp.json()
    assert "total_patients" in body
    assert "critical_count" in body
