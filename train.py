
import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    classification_report
)

# ----------------------------------
# 1. Load dataset
# ----------------------------------

print("Loading Titanic dataset...")

df = pd.read_csv("data/train.csv")

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

# ----------------------------------
# 2. Select features and target
# ----------------------------------

features = [
    "Pclass",
    "Sex",
    "Age",
    "SibSp",
    "Parch",
    "Fare",
    "Embarked"
]

X = df[features]
y = df["Survived"]

# ----------------------------------
# 3. Preprocessing
# ----------------------------------

numeric_features = [
    "Pclass", "Age", "SibSp", "Parch", "Fare"
]

categorical_features = ["Sex", "Embarked"]

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

# ----------------------------------
# 4. Train/test split
# ----------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# ----------------------------------
# 5. Define ML models
# ----------------------------------

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
}

results = []
best_accuracy = -1
best_model = None
best_model_name = None

# ----------------------------------
# 6. Train and evaluate
# ----------------------------------

for name, model in models.items():

    print(f"\nTraining {name}...")

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", model)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )

    print(f"\n{name} Results")
    print("------------------------------")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")

    print("\nClassification Report:")
    print(classification_report(
        y_test, predictions, zero_division=0
    ))

    results.append({
        "model": name,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall
    })

    # Select best model based on accuracy
    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = pipeline
        best_model_name = name

# ----------------------------------
# 7. Save best model using joblib
# ----------------------------------

os.makedirs("models", exist_ok=True)

model_path = "models/best_titanic_model.joblib"

joblib.dump(best_model, model_path)

print("\nModel training completed!")
print("Best model:", best_model_name)
print(f"Best accuracy: {best_accuracy:.4f}")
print("Model saved at:", model_path)

# ----------------------------------
# 8. Save evaluation results
# ----------------------------------

results_df = pd.DataFrame(results)

results_df.to_csv(
    "models/model_metrics.csv",
    index=False
)

print("\nModel comparison:")
print(results_df.to_string(index=False))

print("\nAll tasks completed successfully!")
