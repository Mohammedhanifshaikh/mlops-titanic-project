import os
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

FEATURES = [
    "Pclass", "Sex", "Age", "SibSp",
    "Parch", "Fare", "Embarked"
]

NUMERIC_FEATURES = [
    "Pclass", "Age", "SibSp", "Parch", "Fare"
]

CATEGORICAL_FEATURES = ["Sex", "Embarked"]

print("Loading training and validation datasets...")

train_df = pd.read_csv("data/processed/train.csv")
validation_df = pd.read_csv("data/processed/validation.csv")

X_train = train_df[FEATURES]
y_train = train_df["Survived"]

X_validation = validation_df[FEATURES]
y_validation = validation_df["Survived"]

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, NUMERIC_FEATURES),
    ("cat", categorical_transformer, CATEGORICAL_FEATURES)
])

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
}

best_model = None
best_model_name = None
best_accuracy = -1

for name, classifier in models.items():
    print(f"\nTraining {name}...")

    model_pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    model_pipeline.fit(X_train, y_train)

    predictions = model_pipeline.predict(X_validation)
    accuracy = accuracy_score(y_validation, predictions)

    print(f"{name} validation accuracy: {accuracy:.4f}")

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = model_pipeline
        best_model_name = name

os.makedirs("artifacts", exist_ok=True)

joblib.dump(best_model, "artifacts/best_titanic_model.joblib")

print("\nTraining completed!")
print("Selected model:", best_model_name)
print(f"Validation accuracy: {best_accuracy:.4f}")
print("Model saved: artifacts/best_titanic_model.joblib")
