import numpy as np
import pandas as pd

from src.data import make_demo_data
from src.features import build_features, FEATURES


def _df():
    solar, weather = make_demo_data()
    return build_features(solar, weather)


def test_no_missing_values():
    df = _df()
    assert not df[FEATURES + ["solar_mw"]].isna().any().any()


def test_solar_non_negative():
    assert (_df()["solar_mw"] >= 0).all()


def test_cyclical_features_in_range():
    df = _df()
    for col in ["hour_sin", "hour_cos", "doy_sin", "doy_cos"]:
        assert df[col].between(-1, 1).all()


def test_hourly_index_unique_and_sorted():
    df = _df()
    assert df.index.is_unique and df.index.is_monotonic_increasing


def test_train_test_years_do_not_overlap():
    df = _df()
    assert set(df[df.year == 2024].index).isdisjoint(df[df.year == 2025].index)
