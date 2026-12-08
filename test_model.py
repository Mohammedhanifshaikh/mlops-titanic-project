import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression


def test_model_training_and_prediction(tmp_path):

    # Small sample dataset for independent model testing
    data = pd.DataFrame({
        "Pclass": [1, 3, 2, 1, 3, 2, 1, 3],
        "Sex": [
            "female", "male", "female", "male",
            "female", "male", "female", "male"
        ],
        "Age": [25, 22, 30, 40, 18, 35, 28, 20],
        "SibSp": [0, 1, 0, 1, 0, 0, 1, 2],
        "Parch": [0, 0, 1, 0, 0, 0, 1, 0],
        "Fare": [80, 7, 25, 10, 50, 12, 60, 8],
        "Embarked": ["S", "S", "C", "S", "C", "Q", "C", "S"],
    })

    target = [1, 0, 1, 0, 1, 0, 1, 0]

    numeric_features = [
        "Pclass",
        "Age",
        "SibSp",
        "Parch",
        "Fare",
    ]

    categorical_features = [
        "Sex",
        "Embarked",
    ]

    # Preprocessing
    preprocessor = ColumnTransformer([
        (
            "numeric",
            StandardScaler(),
            numeric_features,
        ),
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features,
        ),
    ])

    # Machine learning pipeline
    model = Pipeline([
        ("preprocessor", preprocessor),
        (
            "classifier",
            LogisticRegression(max_iter=500),
        ),
    ])

    # Train model
    model.fit(data, target)

    # Generate predictions
    predictions = model.predict(data)

    assert len(predictions) == len(target)
    assert set(predictions).issubset({0, 1})

    # Save model
    model_path = tmp_path / "test_model.joblib"

    joblib.dump(model, model_path)

    assert model_path.exists()

    # Load saved model
    loaded_model = joblib.load(model_path)

    # Test loaded model
    loaded_predictions = loaded_model.predict(data)

    assert len(loaded_predictions) == len(target)
    assert set(loaded_predictions).issubset({0, 1})
