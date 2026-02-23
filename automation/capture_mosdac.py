from playwright.sync_api import sync_playwright
from PIL import Image, ImageEnhance
from datetime import datetime
import time
import os

# =========================
# CONFIGURATION
# =========================
URL = "https://www.mosdac.gov.in/live/index.html"

# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
LIVE_DIR = os.path.join(BASE_DIR, "live_data")
HISTORY_DIR = os.path.join(LIVE_DIR, "history")

FULL_IMG = os.path.join(LIVE_DIR, "full.png")
INDIA_IMG = os.path.join(LIVE_DIR, "india.png")

# Create directories
os.makedirs(LIVE_DIR, exist_ok=True)
os.makedirs(HISTORY_DIR, exist_ok=True)

# Timestamp for history
timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M")

# =========================
# STEP 1: OPEN MOSDAC & SCREENSHOT
# =========================
with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page(
        viewport={"width": 1920, "height": 1080}
    )

    page.goto(URL, timeout=60000)
    time.sleep(12)  # allow satellite image to fully load

    page.screenshot(path=FULL_IMG)
    browser.close()

print("Full MOSDAC screenshot saved")

# =========================
# STEP 2: CROP INDIA REGION
# =========================
img = Image.open(FULL_IMG)

# India-focused crop (tune ONCE if required)
crop_box = (380, 260, 1520, 880)
img = img.crop(crop_box)

# =========================
# STEP 3: MATCH TRAINING IMAGE STYLE
# =========================

# Convert to grayscale (CRITICAL)
img = img.convert("L")

# Resize to CNN input size
img = img.resize((224, 224))

# Enhance contrast to highlight cloud structures
img = ImageEnhance.Contrast(img).enhance(1.6)

# Reduce brightness to suppress land/ocean
img = ImageEnhance.Brightness(img).enhance(0.9)

# =========================
# STEP 4: SAVE IMAGES
# =========================

# 1️⃣ Always overwrite latest image (USED FOR PREDICTION)
img.save(INDIA_IMG)

# 2️⃣ Save timestamped copy (FOR HISTORY / FUTURE LSTM)
history_path = os.path.join(HISTORY_DIR, f"india_{timestamp}.png")
img.save(history_path)
