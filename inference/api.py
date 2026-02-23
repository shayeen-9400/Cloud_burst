from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import tensorflow as tf
import numpy as np
from PIL import Image
import pandas as pd
import os
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

from inference.gfs_fetch import get_gfs_tabular


# =================================================
# FastAPI app
# =================================================
app = FastAPI(title="Cloudburst Risk Prediction API", version="1.0")

# Allow browser dashboard to call the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =================================================
# Training-time normalization (TABULAR)
# =================================================
means_temp_prec = [288.617, 0.00093]
std_devs_temp_prec = [27.138, 0.00170]

means_temp_prec_tf = tf.constant(means_temp_prec, dtype=tf.float32)
std_devs_temp_prec_tf = tf.constant(std_devs_temp_prec, dtype=tf.float32)


def stat_scaler_tf(x):
    return (x - means_temp_prec_tf) / (std_devs_temp_prec_tf + 1e-6)


# =================================================
# Load trained hybrid CNN + FNN model
# =================================================
MODEL_PATH = "notebooks/models/final_binary_model.h5"

model = tf.keras.models.load_model(
    MODEL_PATH,
    custom_objects={
        "preprocess_input": preprocess_input,
        "stat_scaler_tf": stat_scaler_tf
    }
)


# =================================================
# Image preprocessing (MATCH TRAINING)
# =================================================
def preprocess_image(image_path):
    img = Image.open(image_path).convert("RGB")
    img = img.resize((224, 224))
    img = np.array(img)
    img = np.expand_dims(img, axis=0)  # (1,224,224,3)
    return img


# =================================================
# Health check
# =================================================
@app.get("/status")
def status():
    return {"status": "online", "model": "hybrid-cnn-fnn", "version": "1.0"}


# =================================================
# Prediction endpoint (LIVE — uses live satellite image + GFS)
# =================================================
@app.post("/predict")
def predict():
    image_path = "live_data/india.png"
    img = preprocess_image(image_path)

    temp_2m, precip = get_gfs_tabular(lat=20.0, lon=78.0)
    tab = np.array([[temp_2m, precip]], dtype=np.float32)

    pred = model.predict([img, tab])
    probability = float(pred[0][0])

    # Save to history
    _save_history(temp_2m, precip, probability)

    return {
        "cloudburst_probability": probability,
        "temp_2m_kelvin": temp_2m,
        "precip_meters": precip,
        "prediction": "RISK" if probability >= 0.5 else "NO RISK"
    }


# =================================================
# Manual prediction endpoint (custom temp + precip)
# =================================================
class ManualInput(BaseModel):
    temp_kelvin: float = 289.0
    precip_meters: float = 0.001


@app.post("/predict/manual")
def predict_manual(body: ManualInput):
    image_path = "live_data/india.png"
    img = preprocess_image(image_path)

    tab = np.array([[body.temp_kelvin, body.precip_meters]], dtype=np.float32)
    pred = model.predict([img, tab])
    probability = float(pred[0][0])

    _save_history(body.temp_kelvin, body.precip_meters, probability)

    return {
        "cloudburst_probability": probability,
        "temp_2m_kelvin": body.temp_kelvin,
        "precip_meters": body.precip_meters,
        "prediction": "RISK" if probability >= 0.5 else "NO RISK"
    }


# =================================================
# History endpoint — returns prediction_history.csv as JSON
# =================================================
@app.get("/history")
def get_history():
    path = "prediction_history.csv"
    if not os.path.exists(path):
        return {"records": []}
    df = pd.read_csv(path)
    return {"records": df.to_dict(orient="records")}


# =================================================
# Internal helper: append prediction to CSV
# =================================================
def _save_history(temp, precip, prob):
    from datetime import datetime
    record = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "temperature_K": temp,
        "precipitation_m": precip,
        "risk_probability": round(prob, 4),
        "prediction": "RISK" if prob >= 0.5 else "NO RISK"
    }
    df = pd.DataFrame([record])
    path = "prediction_history.csv"
    if os.path.exists(path):
        df.to_csv(path, mode="a", header=False, index=False)
    else:
        df.to_csv(path, index=False)

