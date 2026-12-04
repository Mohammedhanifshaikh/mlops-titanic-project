
import os
import joblib
import mlflow
import mlflow.sklearn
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
    f1_score,
    classification_report
)

# ----------------------------------
# 1. MLflow configuration
# ----------------------------------

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("Titanic Survival Prediction")

print("MLflow tracking configured!")
print("Experiment: Titanic Survival Prediction")

# ----------------------------------
# 2. Load dataset
# ----------------------------------

print("\nLoading Titanic dataset...")

df = pd.read_csv("data/train.csv")

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

# ----------------------------------
# 3. Select features and target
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
# 4. Preprocessing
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
# 5. Train/test split
# ----------------------------------

TEST_SIZE = 0.2
RANDOM_STATE = 42

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# ----------------------------------
# 6. Define ML models
# ----------------------------------

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000
    ),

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
# 7. Train, evaluate and track
# ----------------------------------

for name, model in models.items():

    print(f"\nTraining {name}...")

    with mlflow.start_run(run_name=name):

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

        f1 = f1_score(
            y_test, predictions, zero_division=0
        )

        # Log model parameters
        mlflow.log_params(model.get_params())

        mlflow.log_param("test_size", TEST_SIZE)
        mlflow.log_param("split_random_state", RANDOM_STATE)
        mlflow.log_param("features", ",".join(features))

        # Log evaluation metrics
        mlflow.log_metrics({
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1
        })

        # Log model artifact
        mlflow.sklearn.log_model(
            pipeline,
            name="model",
            skops_trusted_types=[
                "numpy.dtype",
                "sklearn.tree._tree.Tree"
                ]
        )

        print(f"\n{name} Results")
        print("------------------------------")
        print(f"Accuracy:  {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1 Score:  {f1:.4f}")

        print("\nClassification Report:")
        print(classification_report(
            y_test,
            predictions,
            zero_division=0
        ))

        results.append({
            "model": name,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1
        })

        # Select best model based on accuracy
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_model = pipeline
            best_model_name = name

        print(f"MLflow run logged: {name}")

# ----------------------------------
# 8. Save best model
# ----------------------------------

os.makedirs("models", exist_ok=True)

model_path = "models/best_titanic_model.joblib"

joblib.dump(best_model, model_path)

print("\nModel training completed!")
print("Best model:", best_model_name)
print(f"Best accuracy: {best_accuracy:.4f}")
print("Model saved at:", model_path)

# ----------------------------------
# 9. Save evaluation results
# ----------------------------------

results_df = pd.DataFrame(results)

results_df.to_csv(
    "models/model_metrics.csv",
    index=False
)

print("\nModel comparison:")
print(results_df.to_string(index=False))

print("\nAll tasks completed successfully!")
print("MLflow experiment tracking completed!")
