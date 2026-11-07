"""Build the model inputs from data that is public one hour before each period."""

import holidays
import pandas as pd

from imbalance import config
from imbalance.baselines import last_public_result, make_target

HOUR = 4  # quarter-hours


def build_features(data):
    """Return one row of features per period."""
    wind = data["wind_onshore_forecast"] + data["wind_offshore_forecast"]
    residual_load = data["load_forecast"] - data["solar_forecast"] - wind
    midpoint = (data["shortage_price"] + data["surplus_price"]) / 2
    gap = midpoint - data["day_ahead_price"]
    target = make_target(data)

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
            # Calendar, in Dutch time.
            "hour": local.hour,
            "weekday": local.weekday,
            "holiday": [int(day in dutch_holidays) for day in local.date],
        },
        index=data.index,
    )
