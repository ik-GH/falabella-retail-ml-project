
from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np
import pandas as pd

# Initialize FastAPI
app = FastAPI(
    title="Retail Demand Prediction API",
    description="API for predicting retail SKU demand",
    version="1.0"
)

# Load saved ML model
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

model_path = PROJECT_ROOT / "models" / "retail_demand_model.pkl"

model_bundle = joblib.load(model_path)

model = model_bundle["model"]
features = model_bundle["features"]


# Define input structure
class DemandInput(BaseModel):
    lag_7: float
    lag_14: float
    lag_28: float
    rolling_mean_7: float
    rolling_mean_28: float
    day_of_week: int
    month: int
    day: int
    week_of_year: int


# Home endpoint
@app.get("/")
def home():
    return {
        "message": "Retail Demand Prediction API is running"
    }


# Prediction endpoint
@app.post("/predict")
def predict_demand(data: DemandInput):

    input_data = pd.DataFrame(
        [data.model_dump()],
        columns=features
    )

    prediction = model.predict(input_data)

    predicted_sales = max(float(prediction[0]), 0)

    return {
        "predicted_sales_qty": round(predicted_sales, 2)
    }
