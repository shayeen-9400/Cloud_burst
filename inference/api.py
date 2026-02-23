from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import tensorflow as tf
import numpy as np
from PIL import Image
import pandas as pd
import os
import threading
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
# Delete history endpoint — wipes the CSV
# =================================================
@app.delete("/history")
def delete_history():
    path = "prediction_history.csv"
    if os.path.exists(path):
        os.remove(path)
        return {"message": "Prediction history cleared successfully"}
    return {"message": "No history file found"}


# =================================================
# Auto-clear scheduler — runs every 1 hour
# =================================================
CLEAR_INTERVAL_SECONDS = 3600  # 1 hour

def _auto_clear_history():
    """Delete prediction_history.csv and reschedule itself every hour."""
    path = "prediction_history.csv"
    if os.path.exists(path):
        os.remove(path)
        print(f"[AUTO-CLEAR] prediction_history.csv cleared at interval.")
    # Reschedule for the next hour
    t = threading.Timer(CLEAR_INTERVAL_SECONDS, _auto_clear_history)
    t.daemon = True   # won't block server shutdown
    t.start()


@app.on_event("startup")
def start_auto_clear():
    """Start the hourly auto-clear timer when the server boots."""
    t = threading.Timer(CLEAR_INTERVAL_SECONDS, _auto_clear_history)
    t.daemon = True
    t.start()
    print(f"[AUTO-CLEAR] Prediction history will be cleared every {CLEAR_INTERVAL_SECONDS // 60} minutes.")


# =================================================
# LLM Explanation endpoint
# =================================================
from inference.LLm_explainer import explain_prediction as _llm_explain

class ExplainInput(BaseModel):
    probability:   float
    temp_kelvin:   float  = 289.0
    precip_meters: float  = 0.0
    city:          str | None = None
    state:         str | None = None

@app.post("/explain")
def explain_endpoint(body: ExplainInput):
    """Generate a natural-language LLM explanation of a prediction."""
    result = _llm_explain(
        probability   = body.probability,
        temp_kelvin   = body.temp_kelvin,
        precip_meters = body.precip_meters,
        city          = body.city,
        state         = body.state,
    )
    return result


# =================================================
# Regional heatmap endpoint — 18 Indian cities
# =================================================
INDIA_REGIONS = [
    {"city": "Mumbai",           "state": "Maharashtra",     "lat": 19.08, "lon": 72.88},
    {"city": "Delhi",            "state": "Delhi",           "lat": 28.61, "lon": 77.21},
    {"city": "Chennai",          "state": "Tamil Nadu",      "lat": 13.08, "lon": 80.27},
    {"city": "Kolkata",          "state": "West Bengal",     "lat": 22.57, "lon": 88.36},
    {"city": "Bangalore",        "state": "Karnataka",       "lat": 12.97, "lon": 77.59},
    {"city": "Hyderabad",        "state": "Telangana",       "lat": 17.38, "lon": 78.49},
    {"city": "Pune",             "state": "Maharashtra",     "lat": 18.52, "lon": 73.86},
    {"city": "Ahmedabad",        "state": "Gujarat",         "lat": 23.02, "lon": 72.57},
    {"city": "Jaipur",           "state": "Rajasthan",       "lat": 26.91, "lon": 75.79},
    {"city": "Lucknow",          "state": "Uttar Pradesh",   "lat": 26.85, "lon": 80.95},
    {"city": "Nagpur",           "state": "Maharashtra",     "lat": 21.14, "lon": 79.09},
    {"city": "Bhopal",           "state": "Madhya Pradesh",  "lat": 23.26, "lon": 77.41},
    {"city": "Patna",            "state": "Bihar",           "lat": 25.59, "lon": 85.13},
    {"city": "Bhubaneswar",      "state": "Odisha",          "lat": 20.30, "lon": 85.84},
    {"city": "Thiruvananthapuram","state": "Kerala",         "lat":  8.52, "lon": 76.94},
    {"city": "Guwahati",         "state": "Assam",           "lat": 26.14, "lon": 91.74},
    {"city": "Chandigarh",       "state": "Punjab",          "lat": 30.73, "lon": 76.78},
    {"city": "Srinagar",         "state": "J&K",             "lat": 34.09, "lon": 74.79},
]


def _predict_for_region(region, img):
    """Run GFS fetch + model inference for one city."""
    try:
        temp_k, precip = get_gfs_tabular(lat=region["lat"], lon=region["lon"])
        tab  = np.array([[temp_k, precip]], dtype=np.float32)
        prob = float(model.predict([img, tab], verbose=0)[0][0])
        level = "danger" if prob >= 0.66 else "watch" if prob >= 0.33 else "safe"
        return {
            "city":        region["city"],
            "state":       region["state"],
            "lat":         region["lat"],
            "lon":         region["lon"],
            "probability": round(prob, 4),
            "level":       level,
            "temp_k":      round(temp_k, 2),
            "precip_m":    round(precip, 6),
        }
    except Exception as e:
        return {
            "city":        region["city"],
            "state":       region["state"],
            "lat":         region["lat"],
            "lon":         region["lon"],
            "probability": None,
            "level":       "unknown",
            "error":       str(e),
        }


@app.get("/predict/regions")
def predict_regions():
    """Run predictions for all Indian cities — powers the heatmap."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    image_path = "live_data/india.png"
    img = preprocess_image(image_path)

    results = []
    with ThreadPoolExecutor(max_workers=6) as executor:
        futures = {executor.submit(_predict_for_region, r, img): r for r in INDIA_REGIONS}
        for future in as_completed(futures):
            results.append(future.result())

    # Sort by probability descending so highest risk shows first
    results.sort(key=lambda x: x.get("probability") or 0, reverse=True)
    return {"regions": results, "total": len(results)}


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


