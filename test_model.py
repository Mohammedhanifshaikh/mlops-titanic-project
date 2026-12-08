import joblib
import pandas as pd

from pathlib import Path


def test_saved_model_prediction():
    model_path = Path("artifacts/best_titanic_model.joblib")

    assert model_path.exists(), "Trained model file does not exist"

    model = joblib.load(model_path)

    passenger = pd.DataFrame([{
        "Pclass": 3,
        "Sex": "male",
        "Age": 22,
        "SibSp": 1,
        "Parch": 0,
        "Fare": 7.25,
        "Embarked": "S"
    }])

    prediction = model.predict(passenger)

    assert len(prediction) == 1
    assert int(prediction[0]) in [0, 1]
