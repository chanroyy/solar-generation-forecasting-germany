"""Download and cache solar generation (Energy-Charts / SMARD, CC BY 4.0) and weather (Open-Meteo, CC BY 4.0)."""
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import CITIES, DATA_DIR, TRAIN_YEAR, TEST_YEAR


def fetch_solar_month(year: int, month: int) -> pd.Series:
    """Fetch one month of public net solar generation (MW) for Germany."""
    import requests

    start = pd.Timestamp(year=year, month=month, day=1)
    end = (start + pd.offsets.MonthEnd(1)).date()
    url = "https://api.energy-charts.info/v2/public_power"
    params = {"country": "de", "start": start.date().isoformat(), "end": end.isoformat()}

    for attempt in range(5):
        r = requests.get(url, params=params, timeout=60)
        if r.status_code == 429:  # rate limited: wait and retry
            wait = int(r.headers.get("Retry-After", 40))
            print(f"  rate limited, waiting {wait}s ...")
            time.sleep(wait)
            continue
        r.raise_for_status()
        payload = r.json()
        break
    else:
        raise RuntimeError(f"Could not download {year}-{month:02d}")

    # Find the solar series id (e.g. "solar") from the series list
    series_ids = [s["id"] for s in payload["series"]]
    solar_ids = [s for s in series_ids if "solar" in s.lower()]
    if not solar_ids:
        raise ValueError(f"No solar series found. Available: {series_ids}")
    sid = solar_ids[0]

    rows = [(d["timestamp"], d["values"].get(sid)) for d in payload["data"]]
    s = pd.Series(
        [v for _, v in rows],
        index=pd.to_datetime([t for t, _ in rows], utc=True),
        name="solar_mw",
        dtype="float",
    )
    return s


def load_solar(years) -> pd.Series:
    cache = DATA_DIR / "solar_raw.csv"
    if cache.exists():
        s = pd.read_csv(cache, index_col=0, parse_dates=True)["solar_mw"]
        s.index = pd.to_datetime(s.index, utc=True)
        return s
    parts = []
    for y in years:
        for m in range(1, 13):
            print(f"Downloading solar {y}-{m:02d}")
            parts.append(fetch_solar_month(y, m))
            time.sleep(31)  # respect the API limit of ~2 requests per minute
    s = pd.concat(parts).sort_index()
    s = s[~s.index.duplicated()]
    DATA_DIR.mkdir(exist_ok=True)
    s.to_csv(cache)
    return s


def load_weather(start: str, end: str) -> pd.DataFrame:
    """Hourly weather averaged over five cities (UTC)."""
    import requests

    cache = DATA_DIR / "weather_raw.csv"
    if cache.exists():
        w = pd.read_csv(cache, index_col=0, parse_dates=True)
        w.index = pd.to_datetime(w.index, utc=True)
        return w
    frames = []
    for city, (lat, lon) in CITIES.items():
        print(f"Downloading weather for {city}")
        r = requests.get(
            "https://archive-api.open-meteo.com/v1/archive",
            params={
                "latitude": lat,
                "longitude": lon,
                "start_date": start,
                "end_date": end,
                "hourly": "shortwave_radiation,cloud_cover,temperature_2m",
                "timezone": "UTC",
            },
            timeout=120,
        )
        r.raise_for_status()
        h = r.json()["hourly"]
        df = pd.DataFrame(h)
        df["time"] = pd.to_datetime(df["time"], utc=True)
        frames.append(df.set_index("time"))
    w = pd.concat(frames).groupby(level=0).mean()  # average across cities
    w.columns = ["radiation_wm2", "cloud_cover_pct", "temperature_c"]
    DATA_DIR.mkdir(exist_ok=True)
    w.to_csv(cache)
    return w


def make_demo_data():
    """Synthetic data with a realistic shape, only for testing the pipeline."""
    rng = np.random.default_rng(42)
    idx = pd.date_range(f"{TRAIN_YEAR}-01-01", f"{TEST_YEAR}-12-31 23:00", freq="h", tz="UTC")
    doy = idx.dayofyear.values
    hour = idx.hour.values
    season = 0.55 + 0.45 * np.sin(2 * np.pi * (doy - 80) / 365)
    daylight = np.clip(np.sin(np.pi * (hour - 5) / 14), 0, None)
    cloud = np.clip(rng.normal(60, 25, len(idx)), 0, 100)
    radiation = 900 * season * daylight * (1 - 0.7 * cloud / 100) + rng.normal(0, 10, len(idx)).clip(0)
    temp = 10 + 10 * np.sin(2 * np.pi * (doy - 110) / 365) + 4 * daylight + rng.normal(0, 2, len(idx))
    solar = 60 * radiation * (1 - 0.004 * (temp - 25).clip(0)) + rng.normal(0, 800, len(idx))
    years = (idx - idx[0]).total_seconds() / (365.25 * 24 * 3600)
    solar = np.clip(solar, 0, None) * (1 + 0.2 * np.asarray(years))  # capacity growth
    weather = pd.DataFrame(
        {"radiation_wm2": radiation, "cloud_cover_pct": cloud, "temperature_c": temp}, index=idx
    )
    return pd.Series(solar, index=idx, name="solar_mw"), weather


