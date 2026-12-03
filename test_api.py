
from fastapi.testclient import TestClient

from app import app

client = TestClient(app)


# Reusable valid passenger data
valid_passenger = {
    "Pclass": 3,
    "Sex": "male",
    "Age": 22,
    "SibSp": 1,
    "Parch": 0,
    "Fare": 7.25,
    "Embarked": "S"
}


def test_home_endpoint():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["success"] is True


def test_predict_valid_passenger():
    response = client.post("/predict", json=valid_passenger)

    assert response.status_code == 200

    data = response.json()

    assert data["success"] is True
    assert data["prediction"] in [0, 1]
    assert data["result"] in ["Survived", "Did not survive"]


def test_invalid_passenger_class():
    passenger = valid_passenger.copy()
    passenger["Pclass"] = 5

    response = client.post("/predict", json=passenger)

    assert response.status_code == 422
    assert response.json()["success"] is False


def test_invalid_gender():
    passenger = valid_passenger.copy()
    passenger["Sex"] = "unknown"

    response = client.post("/predict", json=passenger)

    assert response.status_code == 422
    assert response.json()["success"] is False


def test_invalid_embarked():
    passenger = valid_passenger.copy()
    passenger["Embarked"] = "X"

    response = client.post("/predict", json=passenger)

    assert response.status_code == 422
    assert response.json()["success"] is False


def test_negative_age():
    passenger = valid_passenger.copy()
    passenger["Age"] = -5

    response = client.post("/predict", json=passenger)

    assert response.status_code == 422


def test_negative_fare():
    passenger = valid_passenger.copy()
    passenger["Fare"] = -10

    response = client.post("/predict", json=passenger)

    assert response.status_code == 422


def test_missing_required_field():
    passenger = valid_passenger.copy()
    del passenger["Age"]

    response = client.post("/predict", json=passenger)

    assert response.status_code == 422
