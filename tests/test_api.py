
from fastapi.testclient import TestClient
from src.api import app

client = TestClient(app)

def test_health():
    response = client.get("/health")
    assert response.status_code == 200

def test_prediction():
    data = {
        "residents": 1500,
        "weekday": "Mon",
        "meal_type": "Lunch",
        "is_exam": 0,
        "exam_intensity": 0,
        "menu_popularity": 1.0,
        "weather": "Clear",
        "previous_attendance_rate": 0.82,
        "attendance_rate": 0.84
    }
    response = client.post("/predict", json=data)
    assert response.status_code == 200
    assert response.json()["estimated_meals"] >= 0

def test_negative_attendance_rejected():
    data = {
        "residents": 1500,
        "weekday": "Mon",
        "meal_type": "Lunch",
        "is_exam": 0,
        "exam_intensity": 0,
        "menu_popularity": 1.0,
        "weather": "Clear",
        "previous_attendance_rate": -0.2,
        "attendance_rate": 0.84
    }
    assert client.post("/predict", json=data).status_code == 422
