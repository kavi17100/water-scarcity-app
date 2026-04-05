from pydantic import BaseModel

class PredictionInput(BaseModel):
    value: float