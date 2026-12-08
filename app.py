
import logging

import mlflow
import pandas as pd

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.encoders import jsonable_encoder
from starlette.exceptions import HTTPException as StarletteHTTPException
from pydantic import BaseModel, Field


# ----------------------------------
# 1. Logging configuration
# ----------------------------------

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ----------------------------------
# 2. MLflow configuration
# ----------------------------------

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_registry_uri("sqlite:///mlflow.db")

MODEL_URI = "models:/TitanicSurvivalModel@champion"


# ----------------------------------
# 3. Initialize FastAPI
# ----------------------------------

app = FastAPI(
    title="Titanic Survival Prediction API",
    description="Machine Learning API using MLflow Model Registry",
    version="3.0.0"
)


# ----------------------------------
# 4. Load champion model lazily
# ----------------------------------

model = None


def load_champion_model():
    try:
        loaded_model = mlflow.pyfunc.load_model(MODEL_URI)

        logger.info(
            "Titanic champion model loaded successfully "
            "from MLflow Registry"
        )

        return loaded_model

    except Exception:
        logger.exception(
            "Failed to load champion model from MLflow Registry"
        )
        raise


def get_model():
    global model

    if model is None:
        model = load_champion_model()

    return model


# ----------------------------------
# 5. Passenger input validation
# ----------------------------------

class Passenger(BaseModel):

    Pclass: int = Field(ge=1, le=3)

    Sex: str

    Age: float = Field(
        ge=0,
        le=100,
        allow_inf_nan=False
    )

    SibSp: int = Field(ge=0)

    Parch: int = Field(ge=0)

    Fare: float = Field(
        ge=0,
        allow_inf_nan=False
    )

    Embarked: str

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


# ----------------------------------
# 6. Validation exception handler
# ----------------------------------

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request,
    exc: RequestValidationError
):

    errors = [
        {
            "field": ".".join(str(part) for part in error["loc"]),
            "message": error["msg"],
            "type": error["type"]
        }
        for error in exc.errors()
    ]

    return JSONResponse(
        status_code=422,
        content={
            "success": False,
            "message": "Request validation failed",
            "errors": jsonable_encoder(errors)
        }
    )


# ----------------------------------
# 7. HTTP exception handler
# ----------------------------------

@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(
    request: Request,
    exc: StarletteHTTPException
):

    return JSONResponse(
        status_code=exc.status_code,
        content={
            "success": False,
            "message": str(exc.detail),
            "detail": jsonable_encoder(exc.detail)
        },
        headers=exc.headers
    )


# ----------------------------------
# 8. Home endpoint
# ----------------------------------

@app.get("/")
def home():

    return {
        "success": True,
        "message": "Titanic ML Prediction API is running",
        "model": "TitanicSurvivalModel",
        "model_alias": "champion"
    }


# ----------------------------------
# 9. Health check endpoint
# ----------------------------------

@app.get("/health")
def health_check():

    return {
        "success": True,
        "status": "healthy",
        "model_loaded": model is not None
    }


# ----------------------------------
# 10. Prediction endpoint
# ----------------------------------

@app.post("/predict")
def predict_survival(passenger: Passenger):

    try:

        # Validate gender
        if passenger.Sex.lower() not in ["male", "female"]:

            raise HTTPException(
                status_code=422,
                detail="Sex must be either male or female"
            )

        # Validate embarkation port
        if passenger.Embarked.upper() not in ["C", "Q", "S"]:

            raise HTTPException(
                status_code=422,
                detail="Embarked must be C, Q, or S"
            )

        # Prepare model input
        input_data = pd.DataFrame([{
            "Pclass": passenger.Pclass,
            "Sex": passenger.Sex.lower(),
            "Age": passenger.Age,
            "SibSp": passenger.SibSp,
            "Parch": passenger.Parch,
            "Fare": passenger.Fare,
            "Embarked": passenger.Embarked.upper()
        }])

        # Predict using MLflow champion model
        prediction = get_model().predict(input_data)[0]

        survived = int(prediction)

        # Return prediction
        return {
            "success": True,
            "prediction": survived,
            "survived": bool(survived),
            "result": (
                "Survived"
                if survived == 1
                else "Did not survive"
            ),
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
