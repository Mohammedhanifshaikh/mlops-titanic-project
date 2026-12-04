
import time
import mlflow
from mlflow.tracking import MlflowClient

# ----------------------------------
# 1. MLflow configuration
# ----------------------------------

TRACKING_URI = "sqlite:///mlflow.db"
EXPERIMENT_NAME = "Titanic Hyperparameter Tuning"
MODEL_NAME = "TitanicSurvivalModel"

mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_registry_uri(TRACKING_URI)

client = MlflowClient()

print("MLflow Registry configured!")

# ----------------------------------
# 2. Find the tuning experiment
# ----------------------------------

experiment = client.get_experiment_by_name(EXPERIMENT_NAME)

if experiment is None:
    raise Exception(f"Experiment not found: {EXPERIMENT_NAME}")

print("Experiment:", EXPERIMENT_NAME)

# ----------------------------------
# 3. Find the best experiment
# ----------------------------------

runs = client.search_runs(
    experiment_ids=[experiment.experiment_id],
    order_by=["metrics.accuracy DESC"],
    max_results=1
)

if not runs:
    raise Exception("No completed experiment runs found!")

best_run = runs[0]

best_accuracy = best_run.data.metrics["accuracy"]
best_run_id = best_run.info.run_id

print("\nBest experiment found!")
print("Run ID:", best_run_id)
print(f"Accuracy: {best_accuracy:.4f}")

# ----------------------------------
# 4. Register the best model
# ----------------------------------

model_uri = f"runs:/{best_run_id}/model"

print("\nRegistering best model...")

registered_model = mlflow.register_model(
    model_uri=model_uri,
    name=MODEL_NAME
)

version = registered_model.version

print("Model registered successfully!")
print("Model name:", MODEL_NAME)
print("Model version:", version)

# ----------------------------------
# 5. Wait until model is ready
# ----------------------------------

for attempt in range(30):

    model_version = client.get_model_version(
        name=MODEL_NAME,
        version=version
    )

    if model_version.status == "READY":
        break

    if model_version.status == "FAILED":
        raise Exception("Model registration failed!")

    time.sleep(2)

else:
    raise TimeoutError("Model registration is still pending.")

# ----------------------------------
# 6. Assign champion alias
# ----------------------------------

client.set_registered_model_alias(
    name=MODEL_NAME,
    alias="champion",
    version=version
)

print("\nChampion alias assigned!")

# ----------------------------------
# 7. Display registered model
# ----------------------------------

print("\n========== MODEL REGISTRY ==========")
print("Model:", MODEL_NAME)
print("Version:", version)
print("Alias: champion")
print(f"Best accuracy: {best_accuracy:.4f}")

print("\nModel registration completed!")

