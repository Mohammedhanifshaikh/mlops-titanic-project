
from pathlib import Path

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


# Initialize FastAPI
app = FastAPI(
    title="Titanic Survival Prediction API",
    description="Predict passenger survival using a trained ML model.",
    version="1.0.0"
)


# Load saved model
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "best_titanic_model.joblib"

model = joblib.load(MODEL_PATH)


# Define input data
class Passenger(BaseModel):
    Pclass: int = Field(ge=1, le=3)
    Sex: str
    Age: float = Field(ge=0, le=100)
    SibSp: int = Field(ge=0)
    Parch: int = Field(ge=0)
    Fare: float = Field(ge=0)
    Embarked: str


# Home endpoint
@app.get("/")
def home():
    return {
        "message": "Titanic ML Prediction API is running!"
    }


# Prediction endpoint
@app.post("/predict")
def predict(passenger: Passenger):

    if passenger.Sex.lower() not in ["male", "female"]:
        raise HTTPException(
            status_code=400,
            detail="Sex must be male or female"
        )

    if passenger.Embarked.upper() not in ["S", "C", "Q"]:
        raise HTTPException(
            status_code=400,
            detail="Embarked must be S, C, or Q"
        )

    try:
        input_data = pd.DataFrame([{
            "Pclass": passenger.Pclass,
            "Sex": passenger.Sex.lower(),
            "Age": passenger.Age,
            "SibSp": passenger.SibSp,
            "Parch": passenger.Parch,
            "Fare": passenger.Fare,
            "Embarked": passenger.Embarked.upper()
        }])

        prediction = int(model.predict(input_data)[0])

        return {
            "prediction": prediction,
            "result": (
                "Survived" if prediction == 1
                else "Did not survive"
            )
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}"
        )
