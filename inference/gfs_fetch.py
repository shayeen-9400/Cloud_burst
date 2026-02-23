# inference/gfs_fetch.py

import requests
from datetime import datetime


def get_gfs_tabular(lat=20.0, lon=78.0):
    """
    Live global weather (Open-Meteo)
    Returns:
        temp_2m_kelvin, precip_meters
    """

    url = (
        "https://api.open-meteo.com/v1/forecast"
        f"?latitude={lat}&longitude={lon}"
        "&hourly=temperature_2m,precipitation"
        "&timezone=UTC"
    )

    r = requests.get(url, timeout=20)
    r.raise_for_status()

    data = r.json()

    # Current UTC hour index
    now = datetime.utcnow()
    times = data["hourly"]["time"]

    # Find closest hour
    idx = min(
        range(len(times)),
        key=lambda i: abs(
            datetime.fromisoformat(times[i]) - now
        )
    )

    # Temperature (°C → K)
    temp_c = data["hourly"]["temperature_2m"][idx]
    temp_k = temp_c + 273.15

    # Precipitation (mm → meters)
    precip_mm = data["hourly"]["precipitation"][idx]
    precip_m = precip_mm / 1000.0

    return float(temp_k), float(precip_m)
