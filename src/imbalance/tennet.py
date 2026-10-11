"""Load TenneT imbalance settlement prices."""

from pathlib import Path

import pandas as pd

from imbalance import config


def load_settlement_prices(folder):
    """Return shortage and surplus prices (EUR/MWh) for the study period, by UTC start time."""
    raw = pd.concat(pd.read_csv(path) for path in sorted(Path(folder).glob("*.csv")))

    # Local times repeat when the clock goes back, so count 15-minute periods (Isp)
    # from local midnight instead.
    day = pd.to_datetime(raw["Timeinterval Start Loc"]).dt.normalize()
    midnight = day.dt.tz_localize(config.LOCAL_TZ).dt.tz_convert("UTC")
    raw["start_utc"] = midnight + pd.to_timedelta((raw["Isp"] - 1) * 15, unit="min")

    prices = raw.set_index("start_utc").sort_index()
    prices = prices[["Price Shortage", "Price Surplus"]]
    prices.columns = ["shortage_price", "surplus_price"]
    in_period = (prices.index >= config.PERIOD_START) & (prices.index < config.PERIOD_END)
    return prices[in_period]
