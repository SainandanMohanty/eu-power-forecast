"""The target, and the two simple forecasts a model has to beat."""

import pandas as pd

from imbalance.publication import earlier_value


def make_target(data):
    """Return 1 where the imbalance price midpoint is above day-ahead, otherwise 0."""
    midpoint = (data["shortage_price"] + data["surplus_price"]) / 2
    return (midpoint > data["day_ahead_price"]).astype(int)


def last_public_result(target):
    """Return the result at the same time two days earlier, or three if not yet public."""
    two_days = earlier_value(target, "settlement_price", pd.Timedelta(days=2))
    three_days = earlier_value(target, "settlement_price", pd.Timedelta(days=3))
    return two_days.fillna(three_days)


def base_rate_forecast(past, future):
    """Always forecast the average of past results."""
    return pd.Series(past["target"].mean(), index=future.index)


def persistence_forecast(past, future):
    """Forecast how often the target was 1 in the past after the same last public result."""
    rates = past.groupby("last_result")["target"].mean()
    return future["last_result"].map(rates)
