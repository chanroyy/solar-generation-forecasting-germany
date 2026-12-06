"""Train, evaluate and export: linear baseline vs gradient boosting with 90% quantile intervals."""
import json

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.config import OUT_DIR, TRAIN_YEAR, TEST_YEAR
from src.data import load_solar, load_weather, make_demo_data
from src.features import build_features, FEATURES
from src.capacity import fetch_installed_solar_mw, hourly_capacity, demo_capacity


def evaluate(y_true, y_pred):
    return {
        "RMSE_MW": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE_MW": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def run(demo: bool = False):
    OUT_DIR.mkdir(exist_ok=True)
    if demo:
        solar, weather = make_demo_data()
    else:
        solar = load_solar([TRAIN_YEAR, TEST_YEAR])
        weather = load_weather(f"{TRAIN_YEAR}-01-01", f"{TEST_YEAR}-12-31")

    df = build_features(solar, weather)
    # Installed capacity grows every year, so model the capacity factor (output / capacity)
    # instead of raw MW; otherwise a model trained on 2024 underestimates 2025.
    cap_monthly = None if demo else fetch_installed_solar_mw()
    df["capacity_mw"] = demo_capacity(df.index) if demo else hourly_capacity(cap_monthly, df.index)
    df["capacity_factor"] = df.solar_mw / df.capacity_mw

    train, test = df[df.year == TRAIN_YEAR], df[df.year == TEST_YEAR]
    print(f"Train rows: {len(train):,} | Test rows: {len(test):,}")
    print(f"Mean installed capacity: {train.capacity_mw.mean()/1000:.1f} GW ({TRAIN_YEAR}) -> "
          f"{test.capacity_mw.mean()/1000:.1f} GW ({TEST_YEAR})")
    X_tr, y_tr, X_te, y_te = train[FEATURES], train.solar_mw, test[FEATURES], test.solar_mw
    cf_tr, cap_te = train.capacity_factor, test.capacity_mw.values
    daylight = X_te.radiation_wm2 > 0

    def gbr(**kw):
        return HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, random_state=0, **kw)

    def coverage(lo_, hi_):
        inside = (y_te >= lo_) & (y_te <= hi_)
        return float(np.mean(inside)), float(np.mean(inside[daylight]))

    # Baseline: linear regression on radiation only
    lin = LinearRegression().fit(X_tr[["radiation_wm2"]], y_tr)
    pred_lin = np.clip(lin.predict(X_te[["radiation_wm2"]]), 0, None)

    # Version 1: gradient boosting on raw MW (point forecast + 5% / 95% quantiles)
    pred_raw = np.clip(gbr().fit(X_tr, y_tr).predict(X_te), 0, None)
    lo_raw = np.clip(gbr(loss="quantile", quantile=0.05).fit(X_tr, y_tr).predict(X_te), 0, None)
    hi_raw = np.clip(gbr(loss="quantile", quantile=0.95).fit(X_tr, y_tr).predict(X_te), 0, None)
    cov_raw, cov_raw_day = coverage(lo_raw, hi_raw)

    # Version 2: gradient boosting on capacity factor, rescaled by the test-period capacity
    pred_gb = np.clip(gbr().fit(X_tr, cf_tr).predict(X_te), 0, None) * cap_te
    lo = np.clip(gbr(loss="quantile", quantile=0.05).fit(X_tr, cf_tr).predict(X_te), 0, None) * cap_te
    hi = np.clip(gbr(loss="quantile", quantile=0.95).fit(X_tr, cf_tr).predict(X_te), 0, None) * cap_te
    cov, cov_day = coverage(lo, hi)

    metrics = {
        "linear_baseline": evaluate(y_te, pred_lin),
        "gradient_boosting_raw_mw": {**evaluate(y_te, pred_raw),
                                     "interval_90pct_coverage_all_hours": cov_raw,
                                     "interval_90pct_coverage_daylight": cov_raw_day},
        "gradient_boosting_capacity_factor": {**evaluate(y_te, pred_gb),
                                              "interval_90pct_coverage_all_hours": cov,
                                              "interval_90pct_coverage_daylight": cov_day},
        "mean_capacity_gw_train": float(train.capacity_mw.mean() / 1000),
        "mean_capacity_gw_test": float(test.capacity_mw.mean() / 1000),
        "train_year": TRAIN_YEAR,
        "test_year": TEST_YEAR,
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "demo_data": demo,
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))

    # ---- Figures ------------------------------------------------------------
    # (a) One summer week: actual vs forecast with interval
    week = test.index[(test.index >= f"{TEST_YEAR}-06-16") & (test.index < f"{TEST_YEAR}-06-23")]
    m = test.index.isin(week)
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.fill_between(test.index[m], lo[m] / 1000, hi[m] / 1000, alpha=0.25, label="90% interval")
    ax.plot(test.index[m], y_te[m] / 1000, lw=1.6, label="Actual")
    ax.plot(test.index[m], pred_raw[m] / 1000, lw=1, ls=":", color="grey", label="Model on raw MW")
    ax.plot(test.index[m], pred_gb[m] / 1000, lw=1.2, ls="--", label="Model on capacity factor")
    ax.set_ylabel("Solar generation (GW)")
    ax.set_title(f"Germany solar generation, one week in June {TEST_YEAR}")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "forecast_week.png", dpi=150)

    # (b) Predicted vs actual
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(y_te / 1000, pred_gb / 1000, s=2, alpha=0.3)
    lim = max(y_te.max(), pred_gb.max()) / 1000
    ax.plot([0, lim], [0, lim], color="grey", lw=1)
    ax.set_xlabel("Actual (GW)")
    ax.set_ylabel("Predicted (GW)")
    ax.set_title("Gradient boosting, test year")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "pred_vs_actual.png", dpi=150)

    # (c) Monthly totals
    monthly = df.solar_mw.groupby([df.year, df.month]).sum() / 1e6  # MWh -> TWh
    fig, ax = plt.subplots(figsize=(8, 4))
    for y in (TRAIN_YEAR, TEST_YEAR):
        ax.plot(monthly.loc[y].index, monthly.loc[y].values, marker="o", label=str(y))
    ax.set_xlabel("Month")
    ax.set_ylabel("Solar generation (TWh)")
    ax.set_title("Monthly solar generation in Germany")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "monthly_generation.png", dpi=150)

    # ---- Tidy export for Power BI -------------------------------------------
    export = test.copy()
    export["forecast_mw"] = pred_gb
    export["baseline_mw"] = pred_lin
    export["forecast_raw_model_mw"] = pred_raw
    export["interval_low_mw"] = lo
    export["interval_high_mw"] = hi
    export["abs_error_mw"] = (export.solar_mw - export.forecast_mw).abs()
    export["in_interval"] = ((export.solar_mw >= lo) & (export.solar_mw <= hi)).astype(int)
    export["timestamp_local"] = export.index.tz_convert("Europe/Berlin").tz_localize(None)
    export["date"] = export.timestamp_local.dt.date
    cols = ["timestamp_local", "date", "month", "hour", "solar_mw", "forecast_mw", "baseline_mw",
            "forecast_raw_model_mw", "interval_low_mw", "interval_high_mw", "abs_error_mw",
            "in_interval", "capacity_mw",
            "radiation_wm2", "cloud_cover_pct", "temperature_c"]
    export[cols].to_csv(OUT_DIR / "powerbi_solar_forecast.csv", index=False)
    print(f"Saved figures, metrics and Power BI export to {OUT_DIR.resolve()}")


