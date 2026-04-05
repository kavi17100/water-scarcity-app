from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import tensorflow as tf
import numpy as np
import joblib
from typing import List

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model and scalers once at startup
model    = tf.keras.models.load_model("model/water_model.h5", compile=False)
scaler_X = joblib.load("model/scaler_X.pkl")
scaler_y = joblib.load("model/scaler_y.pkl")

class TimeStep(BaseModel):
    features: List[float]  # exactly 11 values

class PredictionInput(BaseModel):
    timesteps: List[TimeStep]  # exactly 7 timesteps

@app.get("/")
def root():
    return {"status": "API is running"}

@app.post("/predict")
def predict(data: PredictionInput):
    if len(data.timesteps) != 7:
        return {"error": "Must provide exactly 7 timesteps"}

    for i, ts in enumerate(data.timesteps):
        if len(ts.features) != 11:
            return {"error": f"Timestep {i} must have exactly 11 features"}

    # Shape: (1, 7, 11)
    input_array = np.array([[ts.features for ts in data.timesteps]])

    # Predict (normalized output)
    prediction_scaled = model.predict(input_array)

    # Inverse transform to get real water level in meters
    prediction_real = scaler_y.inverse_transform(prediction_scaled)
    result = float(prediction_real[0][0])

    return {
        "prediction": result,
        "unit": "meters"
    }