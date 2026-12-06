import numpy as np
import pandas as pd


def build_features(solar: pd.Series, weather: pd.DataFrame) -> pd.DataFrame:
    solar_h = solar.resample("h").mean()  # 15-min -> hourly if needed
    df = weather.join(solar_h, how="inner").dropna()
    local = df.index.tz_convert("Europe/Berlin")
    df["hour"] = local.hour
    df["month"] = local.month
    df["doy_sin"] = np.sin(2 * np.pi * local.dayofyear / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * local.dayofyear / 365.25)
    df["hour_sin"] = np.sin(2 * np.pi * local.hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * local.hour / 24)
    df["year"] = local.year
    return df


FEATURES = ["radiation_wm2", "cloud_cover_pct", "temperature_c",
            "hour_sin", "hour_cos", "doy_sin", "doy_cos"]


