
import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# ----------------------------------
# 1. MLflow configuration
# ----------------------------------

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("Titanic Hyperparameter Tuning")

# ----------------------------------
# 2. Load dataset
# ----------------------------------

df = pd.read_csv("data/train.csv")

features = [
    "Pclass", "Sex", "Age",
    "SibSp", "Parch", "Fare", "Embarked"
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

# ----------------------------------
# 5. Hyperparameter combinations
# ----------------------------------

experiments = [
    {"n_estimators": 100, "max_depth": 5},
    {"n_estimators": 200, "max_depth": 5},
    {"n_estimators": 100, "max_depth": 10},
    {"n_estimators": 200, "max_depth": 10},
    {"n_estimators": 200, "max_depth": 15}
]

# ----------------------------------
# 6. Run experiments
# ----------------------------------

results = []

for index, params in enumerate(experiments, start=1):

    print(f"\nRunning Experiment {index}")
    print("Parameters:", params)

    model = RandomForestClassifier(
        n_estimators=params["n_estimators"],
        max_depth=params["max_depth"],
        random_state=42
    )

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", model)
    ])

    with mlflow.start_run(run_name=f"RandomForest_Experiment_{index}"):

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

        # Log hyperparameters
        mlflow.log_params(params)
        mlflow.log_param("random_state", 42)
        mlflow.log_param("test_size", 0.2)

        # Log metrics
        mlflow.log_metrics({
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1
        })

        # Log trained model
        mlflow.sklearn.log_model(
            pipeline,
            name="model",
            skops_trusted_types=[
                "numpy.dtype",
                "sklearn.tree._tree.Tree"
            ]
        )

        results.append({
            "experiment": index,
            "n_estimators": params["n_estimators"],
            "max_depth": params["max_depth"],
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1
        })

        print(f"Accuracy: {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1 Score: {f1:.4f}")

# ----------------------------------
# 7. Save comparison results
# ----------------------------------

results_df = pd.DataFrame(results)

results_df.to_csv(
    "models/hyperparameter_results.csv",
    index=False
)

print("\n========== EXPERIMENT COMPARISON ==========")
print(results_df.to_string(index=False))

best_run = results_df.loc[results_df["accuracy"].idxmax()]

print("\nBest Experiment:")
print(best_run.to_string())

print("\nAll 5 MLflow experiments completed!")

