"""Installed solar capacity in Germany (monthly, Energy-Charts API, CC BY 4.0).

Used to turn generation (MW) into a capacity factor, so that a model trained on one
year still works in a later year after more panels have been installed.
"""
import numpy as np
import pandas as pd

from src.config import DATA_DIR


def fetch_installed_solar_mw() -> pd.Series:
    """Monthly installed solar capacity in MW, value = capacity at the end of each month."""
    import requests

    cache = DATA_DIR / "solar_capacity.csv"
    if cache.exists():
        s = pd.read_csv(cache, index_col=0, parse_dates=True)["capacity_mw"]
        s.index = pd.to_datetime(s.index, utc=True)
        return s

    r = requests.get(
        "https://api.energy-charts.info/v2/installed_power",
        params={"country": "de", "time_step": "monthly"},
        timeout=60,
    )
    r.raise_for_status()
    payload = r.json()

    series = {s["id"]: s for s in payload["series"]}
    print("Installed-power series available:", list(series))
    # solar_dc and solar_ac describe the SAME panels (module vs inverter rating), so use
    # one series only. Generation is measured on the AC side, so prefer AC.
    ids = [next((i for i in ["solar_ac", "solar", "solar_dc"] if i in series), None)]
    if ids[0] is None:
        raise ValueError(f"No solar series found in installed_power response: {list(series)}")
    print("Using series:", ids)

    rows = []
    for d in payload["data"]:
        vals = [d["values"].get(i) for i in ids]
        if any(v is None for v in vals):
            continue
        rows.append((d["timestamp"], float(np.sum(vals))))
    s = pd.Series([v for _, v in rows], index=pd.to_datetime([t for t, _ in rows], utc=True),
                  name="capacity_mw")

    unit = str(series[ids[0]].get("unit", "GW")).upper()
    if unit.startswith("GW"):
        s = s * 1000  # GW -> MW

    s = s.sort_index()
    DATA_DIR.mkdir(exist_ok=True)
    s.to_csv(cache)
    return s


def hourly_capacity(capacity_monthly: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    """Interpolate month-end capacity values linearly onto an hourly index."""
    # Month labels mark the end-of-month value: shift each label to the end of its month
    month_end = capacity_monthly.copy()
    month_end.index = month_end.index + pd.offsets.MonthEnd(0)
    combined = month_end.reindex(month_end.index.union(index)).interpolate(method="time")
    return combined.reindex(index).ffill().bfill()


def demo_capacity(index: pd.DatetimeIndex) -> pd.Series:
    """Synthetic capacity growing ~20% per year, for the --demo run."""
    years = (index - index[0]).total_seconds() / (365.25 * 24 * 3600)
    return pd.Series(80_000 * (1 + 0.2 * years), index=index, name="capacity_mw")
