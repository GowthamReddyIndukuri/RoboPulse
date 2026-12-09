
from fastapi.testclient import TestClient
from backend.main import app

client = TestClient(app)


def test_home_endpoint():
    response = client.get("/")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "online"
    assert data["model"] == "Random Forest"


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"
    assert data["model_loaded"] is True
    assert data["database"] == "connected"


def test_invalid_machine_type():
    payload = {
        "machine_type": "X",
        "air_temperature": 300,
        "process_temperature": 310,
        "rotational_speed": 1500,
        "torque": 45,
        "tool_wear": 120
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_invalid_sensor_temperature():
    payload = {
        "machine_type": "M",
        "air_temperature": 500,
        "process_temperature": 310,
        "rotational_speed": 1500,
        "torque": 45,
        "tool_wear": 120
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 422

def test_machine_prediction_and_history():
    payload = {
        "machine_type": "M",
        "air_temperature": 300,
        "process_temperature": 310,
        "rotational_speed": 1500,
        "torque": 45,
        "tool_wear": 120
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 200

    data = response.json()

    assert data["prediction"] in [0, 1]
    assert data["status"] in ["Normal", "Potential Failure"]
    assert 0 <= data["failure_probability"] <= 1
    assert data["history_id"] > 0
    assert data["message"] == "Prediction saved successfully"
def test_negative_rotational_speed():
    payload = {
        "machine_type": "M",
        "air_temperature": 300,
        "process_temperature": 310,
        "rotational_speed": -100,
        "torque": 45,
        "tool_wear": 120
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 422
