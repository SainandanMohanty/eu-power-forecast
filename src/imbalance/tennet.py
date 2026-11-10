"""Load TenneT imbalance settlement prices and balance delta."""

from pathlib import Path

import pandas as pd

from imbalance import config


def start_times(raw, seconds):
    """Return the UTC start of each row, where rows are `seconds` long.

    Local times repeat when the clock goes back, so count intervals (Isp) from local midnight.
    """
    day = pd.to_datetime(raw["Timeinterval Start Loc"]).dt.normalize()
    midnight = day.dt.tz_localize(config.LOCAL_TZ).dt.tz_convert("UTC")
    return midnight + pd.to_timedelta((raw["Isp"] - 1) * seconds, unit="s")


def load_settlement_prices(folder):
    """Return shortage and surplus prices (EUR/MWh) for the study period, by UTC start time."""
    raw = pd.concat(pd.read_csv(path) for path in sorted(Path(folder).glob("*.csv")))
    raw["start_utc"] = start_times(raw, seconds=15 * 60)

    prices = raw.set_index("start_utc").sort_index()
    prices = prices[["Price Shortage", "Price Surplus"]]
    prices.columns = ["shortage_price", "surplus_price"]
    in_period = (prices.index >= config.PERIOD_START) & (prices.index < config.PERIOD_END)
    return prices[in_period]


def read_balance_delta(path):
    """Return the average net power (MW) TenneT activated in each 15-minute period."""
    with open(path) as file:
        separator = ";" if ";" in file.readline() else ","
    raw = pd.read_csv(path, sep=separator)

    net = 0
    for product in ["Activated Afrr", "Igcc", "Mfrrda"]:
        net = net + raw[f"Power In {product}"] - raw[f"Power Out {product}"]
    net.index = pd.DatetimeIndex(start_times(raw, 12 if "high_res" in path.name else 60))
    return net.resample("15min").mean()


def load_balance_delta(folder):
    """Return balance delta by UTC start time. Positive means TenneT was adding power.

    TenneT replaced the one-minute series with a 12-second one, so use that where we have it.
    """
    paths = set(Path(folder).glob("*.csv"))
    high_res = set(Path(folder).glob("*high_res*.csv"))
    delta = pd.concat([read_balance_delta(path) for path in sorted(paths - high_res)])
    if high_res:
        newer = pd.concat([read_balance_delta(path) for path in sorted(high_res)])
        delta = newer.combine_first(delta)
    return delta.sort_index().to_frame("balance_delta")
