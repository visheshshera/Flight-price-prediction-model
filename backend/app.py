from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ConfigDict
import joblib
import pandas as pd

app = FastAPI()

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR.parent / "xgb_price_model.pkl"

model = joblib.load(MODEL_PATH)


class FlightInput(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    airline: str
    source_city: str
    departure_time: str
    stops: int
    arrival_time: str
    destination_city: str
    cabin_class: str = Field(alias="class")
    duration: float
    days_left: int


# load model
model = joblib.load(MODEL_PATH)

FEATURE_COLUMNS = [
    "airline",
    "source_city",
    "departure_time",
    "stops",
    "arrival_time",
    "destination_city",
    "class",
    "duration",
    "days_left",
]


@app.get("/")
def root():
    return {"message": "Flight Price Prediction API is running"}


@app.post("/predict")
def prediction(data: FlightInput):
    row = data.model_dump(by_alias=True)  # cabin_class -> "class"
    df = pd.DataFrame([row])[FEATURE_COLUMNS]
    try:
        result = model.predict(df)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"predicted_price": float(result[0])}
