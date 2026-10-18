import pandas as pd
import pytest

from imbalance import config
from imbalance.publication import public_from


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


@pytest.mark.parametrize("source", ["load_forecast", "wind_solar_forecast", "day_ahead_price"])
def test_day_ahead_data_is_public_before_the_first_decision_of_the_day(source):
    midnight = utc("2025-09-30 22:00")
    assert (public_from(source, midnight) <= midnight - config.DECISION_LEAD).all()
