from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import numpy as np
import joblib
import os

app = FastAPI(title="Human Vital Signs Risk API")

# Paths
MODEL_PATH = "xgb_model.pkl"
SCALER_PATH = "scaler.pkl"
ENCODER_PATH = "encoder.pkl"

model, scaler, encoder = None, None, None

def load_objects():
    global model, scaler, encoder
    if model is None:
        if not (os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH) and os.path.exists(ENCODER_PATH)):
            raise FileNotFoundError("One or more .pkl files are missing")
        model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        encoder = joblib.load(ENCODER_PATH)

class PatientVitals(BaseModel):
    heart_rate: float
    body_temperature: float
    oxygen_saturation: float
    systolic_bp: float
    diastolic_bp: float

@app.get("/")
def home():
    return {"status": "ok", "message": "API is running. Use POST /predict"}

@app.post("/predict")
def predict_risk(vitals: PatientVitals):
    try:
        load_objects()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    data = np.array([[vitals.heart_rate,
                      vitals.body_temperature,
                      vitals.oxygen_saturation,
                      vitals.systolic_bp,
                      vitals.diastolic_bp]])
    
    data_scaled = scaler.transform(data)
    pred_encoded = model.predict(data_scaled)[0]
    pred_label = encoder.inverse_transform([pred_encoded])[0]
    
    return {"Risk Category": pred_label}

