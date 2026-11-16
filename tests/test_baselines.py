import pandas as pd

from imbalance import config
from imbalance.baselines import (
    balance_delta_forecast,
    base_rate_forecast,
    hour_of_day_forecast,
    last_public_result,
    make_target,
    persistence_forecast,
)


def test_target_compares_the_midpoint_with_day_ahead():
    data = pd.DataFrame(
        {
            "shortage_price": [120, 120, 100],
            "surplus_price": [100, 60, 100],
            "day_ahead_price": [100, 100, 100],
        }
    )
    # Midpoints are 110, 90 and 100. An exact tie is not above.
    assert make_target(data).tolist() == [1, 0, 0]


def test_last_public_result_goes_back_three_days_only_when_two_is_too_recent():
    index = pd.date_range("2025-10-01", "2025-10-06", freq="15min", tz=config.LOCAL_TZ)
    index = index.tz_convert("UTC")
    target = pd.Series(range(len(index)), index=index)
    result = last_public_result(target)

    midnight = pd.Timestamp("2025-10-05", tz=config.LOCAL_TZ)
    one = midnight + pd.Timedelta(hours=1)
    assert result[midnight] == target[midnight - pd.Timedelta(days=3)]
    assert result[one] == target[one - pd.Timedelta(days=2)]


def test_base_rate_forecast_is_the_past_average():
    past = pd.DataFrame({"target": [1, 0, 0, 0]})
    future = pd.DataFrame({"target": [1, 1]})
    assert base_rate_forecast(past, future).tolist() == [0.25, 0.25]


def test_persistence_forecast_uses_past_rates_after_each_result():
    past = pd.DataFrame({"last_result": [1, 1, 0, 0], "target": [1, 1, 1, 0]})
    future = pd.DataFrame({"last_result": [0, 1]})
    assert persistence_forecast(past, future).tolist() == [0.5, 1.0]


def test_hour_of_day_forecast_is_the_past_average_for_that_hour():
    past = pd.DataFrame({"hour": [9, 9, 18, 18], "target": [1, 0, 0, 0]})
    future = pd.DataFrame({"hour": [18, 9]})
    assert hour_of_day_forecast(past, future).tolist() == [0, 0.5]


def test_balance_delta_forecast_uses_past_rates_after_similar_readings():
    past = pd.DataFrame({"balance_delta": range(10), "target": [0, 0, 0, 1, 0, 1, 1, 0, 1, 1]})
    # Below and above anything seen before, and a blank, which gets the base rate.
    future = pd.DataFrame({"balance_delta": [-50, 50, None]})
    assert balance_delta_forecast(past, future).tolist() == [0, 1, 0.5]
