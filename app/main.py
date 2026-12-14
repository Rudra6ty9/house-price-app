"""FastAPI service that serves the California house-price model."""
import os
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

from app.schemas import HouseFeatures, PredictionResponse

MODEL_PATH = os.getenv("MODEL_PATH", "model/model.joblib")
STATIC_DIR = Path(__file__).parent / "static"

# Column order/names must match what the model was trained on.
FEATURE_MAP = {
    "MedInc": "med_inc",
    "HouseAge": "house_age",
    "AveRooms": "ave_rooms",
    "AveBedrms": "ave_bedrms",
    "Population": "population",
    "AveOccup": "ave_occup",
    "Latitude": "latitude",
    "Longitude": "longitude",
}

ml = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the model once on startup, not on every request.
    ml["model"] = joblib.load(MODEL_PATH)
    yield
    ml.clear()


app = FastAPI(
    title="California House Price API",
    version="1.0.0",
    description="Predicts median house value from 1990 census block features.",
    lifespan=lifespan,
)


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in ml}


@app.post("/predict", response_model=PredictionResponse)
def predict(features: HouseFeatures):
    model = ml.get("model")
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    row = {col: getattr(features, field) for col, field in FEATURE_MAP.items()}
    pred = model.predict(pd.DataFrame([row]))[0]  # in units of $100,000
    return PredictionResponse(
        predicted_price=round(float(pred) * 100_000, 2),
        model_name=type(model).__name__,
    )
