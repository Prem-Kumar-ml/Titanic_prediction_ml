import os
import joblib
import pandas as pd
from contextlib import asynccontextmanager
from typing import Optional, List, Dict, Any
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from app.db import init_db, log_prediction, get_recent_predictions, get_db_path


class PassengerInput(BaseModel):
    Pclass: int = Field(default=3, description="Passenger Class (1, 2, or 3)")
    Name: Optional[str] = Field(default="Braund, Mr. Owen Harris", description="Passenger Name")
    Sex: str = Field(default="male", description="Sex (male or female)")
    Age: Optional[float] = Field(default=22.0, description="Age in years")
    SibSp: int = Field(default=0, description="Number of siblings / spouses aboard")
    Parch: int = Field(default=0, description="Number of parents / children aboard")
    Ticket: Optional[str] = Field(default="A/5 21171", description="Ticket number")
    Fare: Optional[float] = Field(default=7.25, description="Passenger fare")
    Cabin: Optional[str] = Field(default=None, description="Cabin number")
    Embarked: Optional[str] = Field(default="S", description="Port of Embarkation (C, Q, S)")

    class Config:
        json_schema_extra = {
            "example": {
                "Pclass": 3,
                "Name": "Braund, Mr. Owen Harris",
                "Sex": "male",
                "Age": 22.0,
                "SibSp": 1,
                "Parch": 0,
                "Ticket": "A/5 21171",
                "Fare": 7.25,
                "Cabin": None,
                "Embarked": "S"
            }
        }


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Initialize SQLite database
    init_db()

    # Load trained model bundle if available
    model_path = os.environ.get("MODEL_PATH", "models/model.joblib")
    if os.path.exists(model_path):
        try:
            app.state.model = joblib.load(model_path)
            print(f"Loaded model bundle from {model_path}")
        except Exception as e:
            print(f"Failed to load model from {model_path}: {e}")
            app.state.model = None
    else:
        app.state.model = None
        print(f"No model bundle found at {model_path}")

    yield

    app.state.model = None


app = FastAPI(
    title="Titanic Survival Prediction API",
    description="FastAPI service for predicting Titanic passenger survival with SQLite prediction logging.",
    version="1.0.0",
    lifespan=lifespan
)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": getattr(app.state, "model", None) is not None
    }


@app.post("/predict")
def predict(passenger: PassengerInput):
    model = getattr(app.state, "model", None)
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded. Please train the model pipeline first."
        )

    input_dict = passenger.dict()
    df = pd.DataFrame([input_dict])

    try:
        pred = int(model.predict(df)[0])
        prob = None
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(df)
            if probs.shape[1] > 1:
                prob = float(probs[0][1])

        # Log prediction to SQLite
        log_prediction(input_data=input_dict, prediction=pred, probability=prob)

        return {
            "prediction": pred,
            "probability": prob,
            "survived": bool(pred == 1)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


@app.get("/predictions")
def predictions(limit: int = Query(default=10, ge=1, le=100)):
    records = get_recent_predictions(limit=limit)
    return {
        "count": len(records),
        "predictions": records
    }
