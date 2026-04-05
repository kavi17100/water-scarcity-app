from fastapi import APIRouter
from app.schemas.prediction import PredictionInput
from app.services.prediction import predict

router = APIRouter()

@router.post("/predict")
def make_prediction(data: PredictionInput):
    result = predict(data.value)
    return {"prediction": result}