import streamlit as st
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from PIL import Image
import os
import pandas as pd
from datetime import datetime

# ---------------------------------
# Page Config
# ---------------------------------
st.set_page_config(
    page_title="Cloudburst Risk Prediction",
    page_icon="🌩️",
    layout="centered"
)

st.title("🌩️ Cloudburst Risk Prediction System")
st.markdown("Hybrid **CNN + FNN** model using satellite images and ERA5 data")

# ---------------------------------
# Load Model (cached)
# ---------------------------------
@st.cache_resource
def load_model():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

    MODEL_PATH = os.path.join(
        BASE_DIR,
        "notebooks",
        "models",
        "final_binary_model.h5"
    )

    # Training-derived normalization values
    means_temp_prec = [288.617, 0.00093]
    std_devs_temp_prec = [27.138, 0.00170]

    means_tf = tf.constant(means_temp_prec, dtype=tf.float32)
    stds_tf = tf.constant(std_devs_temp_prec, dtype=tf.float32)

    def stat_scaler_tf(x):
        return (x - means_tf) / (stds_tf + 1e-6)

    model = tf.keras.models.load_model(
        MODEL_PATH,
        custom_objects={
            "preprocess_input": preprocess_input,
            "stat_scaler_tf": stat_scaler_tf
        }
    )
    return model

model = load_model()
st.success("✅ Model loaded successfully")

# ---------------------------------
# Helper: Save Prediction History
# ---------------------------------
def save_prediction(temp, precip, prob):
    record = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "temperature_K": temp,
        "precipitation_m": precip,
        "risk_probability": round(prob, 4),
        "prediction": "RISK" if prob >= 0.5 else "NO RISK"
    }

    df = pd.DataFrame([record])
    file_path = "prediction_history.csv"

    if os.path.exists(file_path):
        df.to_csv(file_path, mode="a", header=False, index=False)
    else:
        df.to_csv(file_path, index=False)

# ---------------------------------
# Image Upload
# ---------------------------------
st.subheader("📷 Upload Satellite Image")

uploaded_file = st.file_uploader(
    "Upload a cloud/satellite image",
    type=["jpg", "png", "jpeg"]
)

IMG_SIZE = 224

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")

    img = np.array(image)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = preprocess_input(img)
    img = np.expand_dims(img, axis=0)

    # ---------------------------------
    # Tabular Inputs
    # ---------------------------------
    st.subheader("📊 ERA5 Meteorological Inputs")

    temperature = st.number_input(
        "2m Temperature (Kelvin)",
        min_value=250.0,
        max_value=330.0,
        value=289.0,
        step=0.1
    )

    precipitation = st.number_input(
        "Precipitation (meters)",
        min_value=0.0,
        max_value=0.01,
        value=0.001,
        step=0.0001,
        format="%.4f"
    )

    tabular = np.array([[temperature, precipitation]], dtype=np.float32)

    # ---------------------------------
    # Prediction
    # ---------------------------------
    if st.button("🔍 Predict Cloudburst Risk"):
        prob = model.predict([img, tabular])[0][0]

        # Save history
        save_prediction(temperature, precipitation, prob)

        st.markdown("---")
        st.subheader("📈 Prediction Result")

        # 🖼 Image + Result Side-by-Side
        col1, col2 = st.columns(2)

        with col1:
            st.image(image, caption="Uploaded Satellite Image", use_container_width=True)

        with col2:
            # 📊 Probability Gauge
            prob_percent = int(prob * 100)
            st.progress(prob_percent)
            st.write(f"**Risk Probability:** {prob_percent}%")

            st.metric(
                label="Cloudburst Risk Probability",
                value=f"{prob:.3f}"
            )

            if prob >= 0.5:
                st.error("⚠️ HIGH RISK OF CLOUDBURST")
            else:
                st.success("✅ NO CLOUDBURST RISK")

            st.caption("Threshold = 0.5 (Binary Classification)")

# ---------------------------------
# Show Prediction History
# ---------------------------------
st.markdown("---")
st.subheader("💾 Prediction History")

if os.path.exists("prediction_history.csv"):
    history = pd.read_csv("prediction_history.csv")
    st.dataframe(history, use_container_width=True)
else:

    st.info("No prediction history available yet.")
