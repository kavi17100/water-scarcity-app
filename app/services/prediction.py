import joblib
import os

MODEL_PATH = os.path.join(
    os.path.dirname(__file__),
    "../models/model.pkl"
)

model = joblib.load(MODEL_PATH)

def predict(value: float):
    prediction = model.predict([[value]])[0]

    if prediction == 1:
        return "High"
    else:
        return "Low"