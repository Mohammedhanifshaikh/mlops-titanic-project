
from pathlib import Path

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator


app = FastAPI(
    title="Titanic Survival Prediction API",
    description="Predict passenger survival using ML",
    version="1.1.0"
)


# Load trained model
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "best_titanic_model.joblib"

try:
    model = joblib.load(MODEL_PATH)
except Exception as error:
    raise RuntimeError(f"Could not load ML model: {error}")


# Pydantic input schema
class Passenger(BaseModel):

    Pclass: int = Field(ge=1, le=3)
    Sex: str
    Age: float = Field(ge=0, le=100, allow_inf_nan=False)
    SibSp: int = Field(ge=0)
    Parch: int = Field(ge=0)
    Fare: float = Field(ge=0, allow_inf_nan=False)
    Embarked: str

    @field_validator("Sex")
    @classmethod
    def validate_sex(cls, value):
        value = value.strip().lower()

        if value not in ["male", "female"]:
            raise ValueError("Sex must be male or female")

        return value

    @field_validator("Embarked")
    @classmethod
    def validate_embarked(cls, value):
        value = value.strip().upper()

        if value not in ["S", "C", "Q"]:
            raise ValueError("Embarked must be S, C, or Q")

        return value


# Custom validation error response
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request, exc):

    errors = []

    for error in exc.errors():
        field = str(error["loc"][-1])

        errors.append({
            "field": field,
            "message": error["msg"]
        })

    return JSONResponse(
        status_code=422,
        content={
            "success": False,
            "message": "Invalid input data",
            "errors": errors
        }
    )


# Home endpoint
@app.get("/")
def home():
    return {
        "success": True,
        "message": "Titanic ML Prediction API is running"
    }


# Prediction endpoint
@app.post("/predict")
def predict(passenger: Passenger):

    try:
        input_data = pd.DataFrame([{
            "Pclass": passenger.Pclass,
            "Sex": passenger.Sex,
            "Age": passenger.Age,
            "SibSp": passenger.SibSp,
            "Parch": passenger.Parch,
            "Fare": passenger.Fare,
            "Embarked": passenger.Embarked
        }])

        prediction = int(model.predict(input_data)[0])

        return {
            "success": True,
            "prediction": prediction,
            "result": (
                "Survived" if prediction == 1
                else "Did not survive"
            )
        }

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Prediction failed due to an internal server error"
        )
