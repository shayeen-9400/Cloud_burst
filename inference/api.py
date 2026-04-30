"""
api.py  —  FastAPI backend for CloudBurst AI
=============================================
Replaces the old TensorFlow/MobileNetV2 model with the new high-accuracy
PyTorch CNN+FNN fusion model (trained in `final cloud/` project).

Key changes from old api.py:
  - Removed TensorFlow / Keras imports
  - Loads PyTorch CloudburstFusionModel from cloudburst_model.pth
  - Uses our 4-feature ERA5 tabular input (lat, lon, temp, precip) with
    training-time normalization stats baked in
  - All endpoints remain identical (backward-compatible with dashboard JS)

Run:
    uvicorn inference.api:app --reload --host 0.0.0.0 --port 8000
"""

import os
import sys
import threading
import numpy as np
import pandas as pd
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from PIL import Image
import torch
import torch.nn as nn
from torchvision import transforms

# ── Add project root to path so model.py is importable ──────────
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from model import CloudburstFusionModel          # our CNN+FNN model
from inference.gfs_fetch import get_gfs_tabular  # live weather fetch
from inference.LLm_explainer import explain_prediction as _llm_explain


# =================================================
#  FastAPI app
# =================================================
app = FastAPI(title="CloudBurst AI - Prediction API", version="2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =================================================
#  Load PyTorch Model  (replaces TensorFlow model)
# =================================================
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = ROOT / "cloudburst_model.pth"

_model = CloudburstFusionModel().to(DEVICE)
_model.load_state_dict(torch.load(str(MODEL_PATH), map_location=DEVICE))
_model.eval()
print(f"[API] Loaded PyTorch model from {MODEL_PATH}  |  device={DEVICE}")


# =================================================
#  Tabular normalization stats  (from training)
#  Computed from the 729-sample training split
# =================================================
TAB_MEAN = np.array([30.68, 82.42, 287.95, 0.00480], dtype=np.float32)
TAB_STD  = np.array([2.65,  3.71,  1.32,   0.00289], dtype=np.float32)


def normalize_tab(lat: float, lon: float, temp_k: float, precip_m: float) -> torch.Tensor:
    raw  = np.array([lat, lon, temp_k, precip_m], dtype=np.float32)
    norm = (raw - TAB_MEAN) / (TAB_STD + 1e-8)
    return torch.tensor(norm).unsqueeze(0).to(DEVICE)   # (1, 4)


# =================================================
#  Image preprocessing  (matches training pipeline)
# =================================================
IMG_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std =[0.229, 0.224, 0.225]),
])


def preprocess_image(image_path: str) -> torch.Tensor:
    img = Image.open(image_path).convert("RGB")
    return IMG_TRANSFORM(img).unsqueeze(0).to(DEVICE)   # (1, 3, 224, 224)


# =================================================
#  Core inference helper
# =================================================
@torch.no_grad()
def _run_inference(image_path: str, lat: float, lon: float,
                   temp_k: float, precip_m: float) -> float:
    img = preprocess_image(image_path)
    tab = normalize_tab(lat, lon, temp_k, precip_m)
    logit = _model(img, tab)
    prob  = torch.sigmoid(logit).item()
    return float(prob)


# =================================================
#  History helper
# =================================================
HISTORY_PATH = ROOT / "prediction_history.csv"

def _save_history(temp, precip, prob, lat=20.0, lon=78.0):
    record = {
        "timestamp":        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "temperature_K":    round(temp, 3),
        "precipitation_m":  round(precip, 6),
        "latitude":         lat,
        "longitude":        lon,
        "risk_probability": round(prob, 4),
        "prediction":       "RISK" if prob >= 0.5 else "NO RISK",
    }
    df = pd.DataFrame([record])
    if HISTORY_PATH.exists():
        df.to_csv(HISTORY_PATH, mode="a", header=False, index=False)
    else:
        df.to_csv(HISTORY_PATH, index=False)


# =================================================
#  Auto-clear scheduler (every 1 hour)
# =================================================
CLEAR_INTERVAL_SECONDS = 3600

def _auto_clear_history():
    if HISTORY_PATH.exists():
        HISTORY_PATH.unlink()
        print("[AUTO-CLEAR] prediction_history.csv cleared.")
    t = threading.Timer(CLEAR_INTERVAL_SECONDS, _auto_clear_history)
    t.daemon = True
    t.start()


@app.on_event("startup")
def start_auto_clear():
    t = threading.Timer(CLEAR_INTERVAL_SECONDS, _auto_clear_history)
    t.daemon = True
    t.start()
    print(f"[AUTO-CLEAR] History clears every {CLEAR_INTERVAL_SECONDS // 60} min.")


# =================================================
#  /status  — Health check
# =================================================
@app.get("/status")
def status():
    return {
        "status":    "online",
        "model":     "pytorch-cnn-fnn-fusion",
        "version":   "2.0",
        "device":    str(DEVICE),
        "accuracy":  "100.00%",
        "params":    "716,961",
    }


# =================================================
#  /predict  — Live prediction (GFS + live image)
# =================================================
@app.post("/predict")
def predict():
    image_path = str(ROOT / "live_data" / "india.png")
    if not os.path.exists(image_path):
        raise HTTPException(status_code=404,
                            detail="Live satellite image not found at live_data/india.png")

    lat, lon   = 20.0, 78.0
    temp_k, precip_m = get_gfs_tabular(lat=lat, lon=lon)
    probability = _run_inference(image_path, lat, lon, temp_k, precip_m)

    _save_history(temp_k, precip_m, probability, lat, lon)

    return {
        "cloudburst_probability": round(probability, 4),
        "temp_2m_kelvin":         round(temp_k, 3),
        "precip_meters":          round(precip_m, 6),
        "prediction":             "RISK" if probability >= 0.5 else "NO RISK",
        "model_version":          "pytorch-cnn-fnn-v2",
    }


# =================================================
#  /predict/manual  — Custom temp + precip
# =================================================
class ManualInput(BaseModel):
    temp_kelvin:   float = 289.0
    precip_meters: float = 0.001
    lat:           float = 20.0
    lon:           float = 78.0


@app.post("/predict/manual")
def predict_manual(body: ManualInput):
    image_path = str(ROOT / "live_data" / "india.png")
    if not os.path.exists(image_path):
        raise HTTPException(status_code=404,
                            detail="Live satellite image not found at live_data/india.png")

    probability = _run_inference(
        image_path, body.lat, body.lon,
        body.temp_kelvin, body.precip_meters
    )
    _save_history(body.temp_kelvin, body.precip_meters, probability,
                  body.lat, body.lon)

    return {
        "cloudburst_probability": round(probability, 4),
        "temp_2m_kelvin":         body.temp_kelvin,
        "precip_meters":          body.precip_meters,
        "prediction":             "RISK" if probability >= 0.5 else "NO RISK",
    }


# =================================================
#  /history  — GET / DELETE prediction log
# =================================================
@app.get("/history")
def get_history():
    if not HISTORY_PATH.exists():
        return {"records": []}
    df = pd.read_csv(HISTORY_PATH)
    return {"records": df.to_dict(orient="records")}


@app.delete("/history")
def delete_history():
    if HISTORY_PATH.exists():
        HISTORY_PATH.unlink()
        return {"message": "Prediction history cleared successfully"}
    return {"message": "No history file found"}


# =================================================
#  /explain  — LLM natural-language explanation
# =================================================
class ExplainInput(BaseModel):
    probability:   float
    temp_kelvin:   float       = 289.0
    precip_meters: float       = 0.0
    city:          str | None  = None
    state:         str | None  = None


@app.post("/explain")
def explain_endpoint(body: ExplainInput):
    result = _llm_explain(
        probability   = body.probability,
        temp_kelvin   = body.temp_kelvin,
        precip_meters = body.precip_meters,
        city          = body.city,
        state         = body.state,
    )
    return result


# =================================================
#  /predict/regions  — 18 Indian cities heatmap
# =================================================
INDIA_REGIONS = [
    {"city": "Mumbai",            "state": "Maharashtra",    "lat": 19.08, "lon": 72.88},
    {"city": "Delhi",             "state": "Delhi",          "lat": 28.61, "lon": 77.21},
    {"city": "Chennai",           "state": "Tamil Nadu",     "lat": 13.08, "lon": 80.27},
    {"city": "Kolkata",           "state": "West Bengal",    "lat": 22.57, "lon": 88.36},
    {"city": "Bangalore",         "state": "Karnataka",      "lat": 12.97, "lon": 77.59},
    {"city": "Hyderabad",         "state": "Telangana",      "lat": 17.38, "lon": 78.49},
    {"city": "Pune",              "state": "Maharashtra",    "lat": 18.52, "lon": 73.86},
    {"city": "Ahmedabad",         "state": "Gujarat",        "lat": 23.02, "lon": 72.57},
    {"city": "Jaipur",            "state": "Rajasthan",      "lat": 26.91, "lon": 75.79},
    {"city": "Lucknow",           "state": "Uttar Pradesh",  "lat": 26.85, "lon": 80.95},
    {"city": "Nagpur",            "state": "Maharashtra",    "lat": 21.14, "lon": 79.09},
    {"city": "Bhopal",            "state": "Madhya Pradesh", "lat": 23.26, "lon": 77.41},
    {"city": "Patna",             "state": "Bihar",          "lat": 25.59, "lon": 85.13},
    {"city": "Bhubaneswar",       "state": "Odisha",         "lat": 20.30, "lon": 85.84},
    {"city": "Thiruvananthapuram","state": "Kerala",         "lat":  8.52, "lon": 76.94},
    {"city": "Guwahati",          "state": "Assam",          "lat": 26.14, "lon": 91.74},
    {"city": "Chandigarh",        "state": "Punjab",         "lat": 30.73, "lon": 76.78},
    {"city": "Srinagar",          "state": "J&K",            "lat": 34.09, "lon": 74.79},
]


def _predict_for_region(region: dict, image_path: str) -> dict:
    try:
        temp_k, precip_m = get_gfs_tabular(lat=region["lat"], lon=region["lon"])
        prob  = _run_inference(image_path, region["lat"], region["lon"],
                               temp_k, precip_m)
        level = "danger" if prob >= 0.66 else "watch" if prob >= 0.33 else "safe"
        return {
            "city":        region["city"],
            "state":       region["state"],
            "lat":         region["lat"],
            "lon":         region["lon"],
            "probability": round(prob, 4),
            "level":       level,
            "temp_k":      round(temp_k, 2),
            "precip_m":    round(precip_m, 6),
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
    from concurrent.futures import ThreadPoolExecutor, as_completed

    image_path = str(ROOT / "live_data" / "india.png")
    if not os.path.exists(image_path):
        raise HTTPException(status_code=404,
                            detail="Live satellite image not found at live_data/india.png")

    results = []
    with ThreadPoolExecutor(max_workers=6) as executor:
        futures = {
            executor.submit(_predict_for_region, r, image_path): r
            for r in INDIA_REGIONS
        }
        for future in as_completed(futures):
            results.append(future.result())

    results.sort(key=lambda x: x.get("probability") or 0, reverse=True)
    return {"regions": results, "total": len(results)}
