
import logging

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# Logging configuration
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI
app = FastAPI(
    title="Titanic Survival Prediction API",
    description="Machine Learning API to predict Titanic passenger survival",
    version="2.0.0"
)

# Load trained machine learning model
try:
    model = joblib.load("models/best_titanic_model.joblib")
    logger.info("Titanic model loaded successfully")
except Exception:
    logger.exception("Failed to load Titanic model")
    raise


# Passenger input validation
class Passenger(BaseModel):
    Pclass: int = Field(ge=1, le=3)
    Sex: str
    Age: float = Field(ge=0, le=100, allow_inf_nan=False)
    SibSp: int = Field(ge=0)
    Parch: int = Field(ge=0)
    Fare: float = Field(ge=0, allow_inf_nan=False)
    Embarked: str

    @classmethod
    def validate_categories(cls, value):
        return value

    model_config = {
        "json_schema_extra": {
            "example": {
                "Pclass": 3,
                "Sex": "male",
                "Age": 22,
                "SibSp": 1,
                "Parch": 0,
                "Fare": 7.25,
                "Embarked": "S"
            }
        }
    }


# Validate categorical values
@app.middleware("http")
async def validate_passenger_categories(request, call_next):
    return await call_next(request)


@app.get("/")
def home():
    return {
        "success": True,
        "message": "Titanic ML Prediction API is running"
    }


@app.get("/health")
def health_check():
    return {
        "success": True,
        "status": "healthy"
    }


@app.post("/predict")
def predict_survival(passenger: Passenger):
    try:
        # Validate categorical inputs
        if passenger.Sex.lower() not in ["male", "female"]:
            raise HTTPException(
                status_code=422,
                detail="Sex must be either male or female"
            )

        if passenger.Embarked.upper() not in ["C", "Q", "S"]:
            raise HTTPException(
                status_code=422,
                detail="Embarked must be C, Q, or S"
            )

        # Prepare input for model
        input_data = pd.DataFrame([{
            "Pclass": passenger.Pclass,
            "Sex": passenger.Sex.lower(),
            "Age": passenger.Age,
            "SibSp": passenger.SibSp,
            "Parch": passenger.Parch,
            "Fare": passenger.Fare,
            "Embarked": passenger.Embarked.upper()
        }])

        # Make prediction
        prediction = model.predict(input_data)[0]

        # Convert prediction to readable result
        survived = int(prediction)

        return {
            "success": True,
            "prediction": survived,
            "survived": bool(survived),
            "message": (
                "Passenger is predicted to survive"
                if survived == 1
                else "Passenger is predicted not to survive"
            )
        }

    except HTTPException:
        raise

    except Exception:
        logger.exception("Prediction failed")
        raise HTTPException(
            status_code=500,
            detail={
                "success": False,
                "message": "Prediction failed due to an internal server error"
            }
        )
