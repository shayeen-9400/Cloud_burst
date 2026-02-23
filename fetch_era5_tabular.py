import cdsapi
import xarray as xr
from datetime import datetime, timedelta

# -------------------------
# CONFIG
# -------------------------
LAT = 20.0
LON = 77.0
AREA = [LAT + 1, LON - 1, LAT - 1, LON + 1]  # N, W, S, E

# Use latest available ERA5 time (lagged)
target_time = datetime.utcnow() - timedelta(days=6)
year = f"{target_time.year}"
month = f"{target_time.month:02d}"
day = f"{target_time.day:02d}"
hour = f"{target_time.hour // 1:02d}:00"   # ✅ THIS FIXES THE ERROR

print(f"Requesting ERA5 for {year}-{month}-{day} {hour} UTC")

# -------------------------
# DOWNLOAD ERA5
# -------------------------
c = cdsapi.Client()

c.retrieve(
    "reanalysis-era5-single-levels",
    {
        "product_type": "reanalysis",
        "variable": [
            "2m_temperature",
            "total_precipitation"
        ],
        "year": year,
        "month": month,
        "day": day,
        "time": hour,
        "area": AREA,
        "format": "netcdf"   # ✅ must be exactly this
    },
    "live_era5.nc"
)


# -------------------------
# READ NETCDF
# -------------------------
ds = xr.open_dataset("live_era5.grib", engine="cfgrib")

t2m = float(ds["t2m"].mean().values)
tp = float(ds["tp"].mean().values)

print(f"2m Temperature (K): {t2m:.2f}")
print(f"Precipitation (m): {tp:.6f}")
