import json

import pytest
from fastapi.testclient import TestClient

import app as app_module


client = TestClient(app_module.app)


# Mock model for CI and local API testing
@pytest.fixture(autouse=True)
def mock_prediction_model(monkeypatch):
    class FakeModel:
        def predict(self, data):
            return [0]

    monkeypatch.setattr(app_module, "model", FakeModel())


# Valid passenger data used across tests
valid_passenger = {
    "Pclass": 3,
    "Sex": "male",
    "Age": 22,
    "SibSp": 1,
    "Parch": 0,
    "Fare": 7.25,
    "Embarked": "S",
}


# 1. Test home endpoint
def test_home():
    response = client.get("/")

    assert response.status_code == 200


# 2. Test valid passenger prediction
def test_valid_prediction():
    response = client.post("/predict", json=valid_passenger)

    assert response.status_code == 200
    assert response.json()["success"] is True
    assert response.json()["prediction"] in [0, 1]
    assert response.json()["result"] in [
        "Survived",
        "Did not survive",
    ]


# 3. Test invalid passenger class
def test_invalid_passenger_class():
    passenger = valid_passenger.copy()
    passenger["Pclass"] = 5

    response = client.post("/predict", json=passenger)

    assert response.status_code == 422
    assert response.json()["success"] is False


# 4. Test incorrect data types
@pytest.mark.parametrize(
    "field,value",
    [
        ("Pclass", "invalid"),
        ("Age", "invalid"),
        ("SibSp", "invalid"),
        ("Fare", "invalid"),
        ("Parch", "invalid"),
    ],
)
def test_wrong_data_types(field, value):
    passenger = valid_passenger.copy()
    passenger[field] = value

    response = client.post("/predict", json=passenger)

    assert response.status_code == 422
    assert response.json()["success"] is False


# 5. Test missing required fields
@pytest.mark.parametrize(
    "field",
    [
        "Pclass",
        "Sex",
        "Age",
        "SibSp",
        "Parch",
        "Fare",
        "Embarked",
    ],
)
def test_missing_required_fields(field):
    passenger = valid_passenger.copy()
    passenger.pop(field)

    response = client.post("/predict", json=passenger)

    assert response.status_code == 422
    assert response.json()["success"] is False


# 6. Test invalid gender
def test_invalid_gender():
    passenger = valid_passenger.copy()
    passenger["Sex"] = "unknown"

    response = client.post("/predict", json=passenger)

    assert response.status_code == 422
    assert response.json()["success"] is False


# 7. Test invalid embarkation port
def test_invalid_embarked():
    passenger = valid_passenger.copy()
    passenger["Embarked"] = "X"

    response = client.post("/predict", json=passenger)

    assert response.status_code == 422
    assert response.json()["success"] is False


# 8. Test extreme values
@pytest.mark.parametrize(
    "field,value",
    [
        ("Age", -1),
        ("Age", 101),
        ("Fare", -10),
        ("Pclass", 0),
        ("Pclass", 4),
        ("SibSp", -1),
        ("Parch", -1),
    ],
)
def test_extreme_values(field, value):
    passenger = valid_passenger.copy()
    passenger[field] = value

    response = client.post("/predict", json=passenger)

    assert response.status_code == 422
    assert response.json()["success"] is False


# 9. Test non-finite numeric values
@pytest.mark.parametrize(
    "field,raw_value",
    [
        ("Age", "NaN"),
        ("Age", "Infinity"),
        ("Fare", "Infinity"),
    ],
)
def test_non_finite_values(field, raw_value):
    passenger = valid_passenger.copy()
    passenger[field] = "__NONFINITE__"

    request_body = json.dumps(passenger)
    request_body = request_body.replace(
        '"__NONFINITE__"',
        raw_value,
    )

    response = client.post(
        "/predict",
        content=request_body,
        headers={"Content-Type": "application/json"},
    )

    assert response.status_code == 422
    assert response.json()["success"] is False


# 10. Test internal prediction failure
def test_prediction_failure(monkeypatch):
    class BrokenModel:
        def predict(self, data):
            raise RuntimeError("Simulated prediction failure")

    monkeypatch.setattr(app_module, "model", BrokenModel())

    response = client.post("/predict", json=valid_passenger)

    assert response.status_code == 500
    assert response.json()["success"] is False
