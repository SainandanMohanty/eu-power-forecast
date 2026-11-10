import pandas as pd
import pytest

from imbalance import config
from imbalance.publication import earlier_value, public_from


def utc(*times):
    return pd.DatetimeIndex(times, tz="UTC")


def test_settlement_prices_are_public_two_days_after_delivery():
    # Both periods are on 1 October in Dutch time.
    starts = utc("2025-09-30 22:00", "2025-10-01 21:45")
    expected = utc("2025-10-02 22:00", "2025-10-02 22:00")
    assert public_from("settlement_price", starts).equals(expected)


def test_daily_deadline_keeps_its_clock_time_after_the_clocks_change():
    # For 27 October the deadline is 18:00 on the 26th, now winter time.
    starts = utc("2025-10-27 12:00")
    assert public_from("wind_solar_forecast", starts).equals(utc("2025-10-26 17:00"))


def test_balance_delta_is_public_two_minutes_after_the_period_ends():
    starts = utc("2025-10-01 12:00")
    assert public_from("balance_delta", starts).equals(utc("2025-10-01 12:17"))


def test_actual_power_is_public_one_hour_after_the_period_ends():
    starts = utc("2025-10-01 12:00")
    assert public_from("actual_power", starts).equals(utc("2025-10-01 13:15"))


@pytest.mark.parametrize("source", ["load_forecast", "wind_solar_forecast", "day_ahead_price"])
def test_day_ahead_data_is_public_before_the_first_decision_of_the_day(source):
    midnight = utc("2025-09-30 22:00")
    assert (public_from(source, midnight) <= midnight - config.DECISION_LEAD).all()


def test_earlier_value_is_blank_until_it_is_public():
    index = pd.date_range("2025-10-01", "2025-10-05", freq="15min", tz=config.LOCAL_TZ)
    index = index.tz_convert("UTC")
    values = pd.Series(range(len(index)), index=index)

    earlier = earlier_value(values, "settlement_price", pd.Timedelta(days=2))

    # 1 October becomes public at midnight at the start of 3 October, so the first
    # forecast that can use it is for 01:00.
    third = pd.Timestamp("2025-10-03", tz=config.LOCAL_TZ)
    assert pd.isna(earlier[third + pd.Timedelta(minutes=45)])
    assert earlier[third + pd.Timedelta(hours=1)] == values[third - pd.Timedelta(hours=47)]
