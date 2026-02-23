import tensorflow as tf
import numpy as np
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# 🔹 NEW: import live GFS fetcher
from inference.gfs_fetch import get_gfs_tabular

# ---- SAME normalization as training ----
means_temp_prec = [288.617, 0.00093]
std_devs_temp_prec = [27.138, 0.00170]

means_temp_prec_tf = tf.constant(means_temp_prec, dtype=tf.float32)
std_devs_temp_prec_tf = tf.constant(std_devs_temp_prec, dtype=tf.float32)

def stat_scaler_tf(x):
    return (x - means_temp_prec_tf) / (std_devs_temp_prec_tf + 1e-6)

# ---- Load trained hybrid model ----
model = tf.keras.models.load_model(
    "notebooks/models/final_binary_model.h5",
    custom_objects={
        "preprocess_input": preprocess_input,
        "stat_scaler_tf": stat_scaler_tf
    }
)

# ---- Load live MOSDAC image ----
img = Image.open("live_data/india.png")

# 🔥 CRITICAL: grayscale → RGB (CNN expects 3 channels)
img = img.convert("RGB")
img = np.array(img)
img = np.expand_dims(img, axis=0)  # (1,224,224,3)

# ---- 🔹 FETCH LIVE TABULAR DATA (GFS) ----
temp_2m, precip = get_gfs_tabular()

print(f"🌡️ Live Temperature (K): {temp_2m}")
print(f"🌧️ Live Precipitation (m): {precip}")

tabular = np.array([[temp_2m, precip]], dtype=np.float32)

# ---- Predict ----
pred = model.predict([img, tabular])

print("✅ Cloudburst Probability:", float(pred[0][0]))
