
from fastapi.testclient import TestClient
from app import app

client = TestClient(app)

valid_data = {
    "operating_hours": 8,
    "temperature": 60,
    "vibration": 3,
    "workload": 50,
    "pressure": 65,
    "maintenance_days": 15,
    "machine_age": 3
}

def test_health():
    response = client.get("/health")
    assert response.status_code == 200

def test_prediction():
    response = client.post("/predict", json=valid_data)
    assert response.status_code == 200
    assert response.json()["machine_failure_risk"] in [
        "Normal", "High"
    ]

def test_negative_operating_hours():
    data = valid_data.copy()
    data["operating_hours"] = -5

    response = client.post("/predict", json=data)
    assert response.status_code == 422

def test_invalid_temperature():
    data = valid_data.copy()
    data["temperature"] = 250

    response = client.post("/predict", json=data)
    assert response.status_code == 422
