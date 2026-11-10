import numpy as np
import pandas as pd
import pytest

from imbalance import config
from imbalance.features import build_features
from imbalance.join import study_timeline
from imbalance.leakage import COLUMN_SOURCES, find_leaks


@pytest.fixture
def data():
    """Two weeks of made-up data around the October clock change."""
    index = study_timeline()[96 * 18 : 96 * 32]
    values = np.random.default_rng(0).normal(100, 50, (len(index), len(COLUMN_SOURCES)))
    return pd.DataFrame(values, index=index, columns=list(COLUMN_SOURCES))


def test_residual_load_and_its_ramp(data):
    features = build_features(data)
    renewables = data["solar_forecast"] + data["wind_onshore_forecast"] + data["wind_offshore_forecast"]
    residual = data["load_forecast"] - renewables

    assert features["residual_load"].iloc[10] == pytest.approx(residual.iloc[10])
    assert features["residual_load_ramp"].iloc[10] == pytest.approx(residual.iloc[10] - residual.iloc[6])


def test_same_day_features_use_the_latest_public_values(data):
    features = build_features(data)
    delta = data["balance_delta"]
    load_error = data["load_actual"] - data["load_forecast"]

    # Balance delta from 90 minutes earlier, and actual load from 2 hours 15 minutes earlier.
    assert features["balance_delta"].iloc[20] == delta.iloc[14]
    assert features["balance_delta_hour"].iloc[20] == pytest.approx(delta.iloc[11:15].mean())
    assert features["load_error"].iloc[20] == pytest.approx(load_error.iloc[11])


def test_calendar_uses_dutch_time_and_holidays():
    index = pd.DatetimeIndex(["2025-12-24 23:00", "2025-12-29 23:00"], tz="UTC")
    data = pd.DataFrame(100.0, index=index, columns=list(COLUMN_SOURCES))
    calendar = build_features(data)[["hour", "weekday", "holiday"]]

    # In Dutch time these are midnight on Christmas Day (Thursday) and on Tuesday 30 December.
    assert calendar.values.tolist() == [[0, 3, 1], [0, 1, 0]]


def test_features_do_not_use_unpublished_data(data):
    # Every period on the clock-change day and the day after.
    day = data.index.tz_convert(config.LOCAL_TZ).strftime("%Y-%m-%d")
    times = data.index[day.isin(["2025-10-26", "2025-10-27"])]

    assert find_leaks(build_features, data, times) == set()


def test_leakage_check_catches_a_leaky_feature(data):
    def leaky_features(data):
        # Yesterday's settlement prices are not public in time.
        return build_features(data).assign(leak=data["shortage_price"].shift(96))

    assert find_leaks(leaky_features, data, data.index[-20:]) == {"leak"}
