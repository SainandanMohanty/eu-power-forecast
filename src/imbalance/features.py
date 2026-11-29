"""Build the model inputs from data that is public one hour before each period."""

import holidays
import pandas as pd

from imbalance import config
from imbalance.baselines import last_public_result, make_target
from imbalance.publication import earlier_value

HOUR = 4  # quarter-hours

# How far back to look for the newest value that is public at decision time.
BALANCE_DELTA_LAG = pd.Timedelta(minutes=90)
ACTUAL_POWER_LAG = pd.Timedelta(minutes=135)
PUBLISHED_BALANCE_LAG = pd.Timedelta(minutes=75)


def build_features(data):
    """Return one row of features per period."""
    wind = data["wind_onshore_forecast"] + data["wind_offshore_forecast"]
    residual_load = data["load_forecast"] - data["solar_forecast"] - wind
    midpoint = (data["shortage_price"] + data["surplus_price"]) / 2
    gap = midpoint - data["day_ahead_price"]
    target = make_target(data)

    delta = data["balance_delta"]
    load_error = data["load_actual"] - data["load_forecast"]
    solar_error = data["solar_actual"] - data["solar_forecast"]
    wind_error = data["wind_onshore_actual"] + data["wind_offshore_actual"] - wind
    residual_load_error = load_error - solar_error - wind_error

    local = data.index.tz_convert(config.LOCAL_TZ)
    dutch_holidays = holidays.country_holidays("NL", years=range(local[0].year, local[-1].year + 1))

    return pd.DataFrame(
        {
            # Day-ahead forecasts and price for the period itself.
            "load": data["load_forecast"],
            "solar": data["solar_forecast"],
            "wind": wind,
            "residual_load": residual_load,
            "day_ahead_price": data["day_ahead_price"],
            # Change over the hour before.
            "load_ramp": data["load_forecast"].diff(HOUR),
            "solar_ramp": data["solar_forecast"].diff(HOUR),
            "wind_ramp": wind.diff(HOUR),
            "residual_load_ramp": residual_load.diff(HOUR),
            "day_ahead_ramp": data["day_ahead_price"].diff(HOUR),
            # Latest public imbalance prices, from two or three days earlier.
            "last_result": last_public_result(target),
            "last_gap": last_public_result(gap),
            "last_day_average": last_public_result(target.rolling(24 * HOUR).mean()),
            # Balance delta: the latest public period, and the average of the latest hour.
            "balance_delta": earlier_value(delta, "balance_delta", BALANCE_DELTA_LAG),
            "balance_delta_hour": earlier_value(
                delta.rolling(HOUR).mean(), "balance_delta", BALANCE_DELTA_LAG
            ),
            # Latest public forecast errors: actual minus forecast.
            "load_error": earlier_value(load_error, "actual_power", ACTUAL_POWER_LAG),
            "solar_error": earlier_value(solar_error, "actual_power", ACTUAL_POWER_LAG),
            "wind_error": earlier_value(wind_error, "actual_power", ACTUAL_POWER_LAG),
            "residual_load_error": earlier_value(
                residual_load_error, "actual_power", ACTUAL_POWER_LAG
            ),
            # Calendar, in Dutch time.
            "hour": local.hour,
            "weekday": local.weekday,
            "holiday": [int(day in dutch_holidays) for day in local.date],
        },
        index=data.index,
    )


def add_recent_balance(features, data):
    """Add the newest public balance readings and balancing prices to the features."""

    def latest(values):
        return earlier_value(values, "published_balance", PUBLISHED_BALANCE_LAG)

    delta = data["published_delta"]
    return features.assign(
        recent_delta=latest(delta),
        recent_delta_hour=latest(delta.rolling(HOUR).mean()),
        # Balancing prices compared with day-ahead. Blank when that direction was not used.
        up_price_gap=latest(data["published_up_price"]) - data["day_ahead_price"],
        down_price_gap=latest(data["published_down_price"]) - data["day_ahead_price"],
        up_share=latest(data["published_up_share"]),
        down_share=latest(data["published_down_share"]),
    )
