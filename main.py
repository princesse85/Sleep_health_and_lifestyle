from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib

# Load trained model
model = joblib.load("model.pkl")

app = FastAPI(title="Sleep Health Predictor API")

# Define input schema (adjust features according to your dataset)
class SleepInput(BaseModel):
    Sleep_duration: float
    Bedtime: float
    Wake_time: float
    Exercise_frequency: float
    Diet_score: float
    Stress_level: float
    Age: int
    Gender: int

@app.get("/")
def root():
    return {"message": "Sleep Health Predictor API is running!"}

@app.post("/predict")
def predict_sleep_quality(input_data: SleepInput):
    # Convert input to DataFrame
    data = pd.DataFrame([input_data.dict()])
    
    # Predict
    prediction = model.predict(data)[0]
    
    return {"predicted_sleep_quality": int(prediction)}
