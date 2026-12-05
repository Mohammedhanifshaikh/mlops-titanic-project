import os
import json
import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

FEATURES = [
    "Pclass", "Sex", "Age", "SibSp",
    "Parch", "Fare", "Embarked"
]

print("Loading trained model...")

model = joblib.load("artifacts/best_titanic_model.joblib")

print("Loading test dataset...")

test_df = pd.read_csv("data/processed/test.csv")

X_test = test_df[FEATURES]
y_test = test_df["Survived"]

predictions = model.predict(X_test)

metrics = {
    "accuracy": float(accuracy_score(y_test, predictions)),
    "precision": float(
        precision_score(y_test, predictions, zero_division=0)
    ),
    "recall": float(
        recall_score(y_test, predictions, zero_division=0)
    ),
    "f1_score": float(
        f1_score(y_test, predictions, zero_division=0)
    )
}

os.makedirs("reports", exist_ok=True)

with open("reports/metrics.json", "w") as file:
    json.dump(metrics, file, indent=4)

print("\nFinal Test Metrics")
print("------------------")

for name, value in metrics.items():
    print(f"{name}: {value:.4f}")

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    zero_division=0
))

print("\nEvaluation completed!")
print("Metrics saved to reports/metrics.json")
