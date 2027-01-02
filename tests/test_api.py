from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)

VALID_PATIENT = {
    "age": 45, "sex": 1, "cp": 4, "trestbps": 142, "chol": 309, "fbs": 0, "restecg": 2,
    "thalach": 147, "exang": 1, "oldpeak": 0, "slope": 2, "ca": 3, "thal": 7,
}


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_valid_patient():
    response = client.post("/predict", json=VALID_PATIENT)
    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["probability"] <= 1
    assert body["high_risk"] is True
    assert len(body["reasons"]) == 3


def test_impossible_age_is_rejected():
    patient = {**VALID_PATIENT, "age": -5}
    response = client.post("/predict", json=patient)
    assert response.status_code == 422


def test_missing_field_is_rejected():
    patient = VALID_PATIENT.copy()
    del patient["chol"]
    response = client.post("/predict", json=patient)
    assert response.status_code == 422


def test_model_info():
    response = client.get("/model-info")
    assert response.status_code == 200
    assert len(response.json()["features"]) == 13