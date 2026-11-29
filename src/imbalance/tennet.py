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


def read_balance_readings(path):
    """Return each reading in a balance delta file, by UTC start time.

    Net power is in MW, and positive when TenneT was adding power to the grid.
    """
    with open(path) as file:
        separator = ";" if ";" in file.readline() else ","
    raw = pd.read_csv(path, sep=separator)

    net = 0
    for product in ["Activated Afrr", "Igcc", "Mfrrda"]:
        net = net + raw[f"Power In {product}"] - raw[f"Power Out {product}"]
    readings = pd.DataFrame(
        {
            "delta": net,
            "up_price": raw["Highest Upward Regulation Price"],
            "down_price": raw["Lowest Downward Regulation Price"],
        }
    )
    return readings.set_index(pd.DatetimeIndex(start_times(raw, reading_seconds(path))))


def reading_seconds(path):
    """Return the length of each reading. TenneT moved from one minute to 12 seconds."""
    return 12 if "high_res" in path.name else 60


def load_balance_delta(folder):
    """Return average net power in each 15-minute period, by UTC start time."""

    def summarise(paths):
        readings = pd.concat([read_balance_readings(path) for path in paths])
        return readings[["delta"]].resample("15min").mean()

    return combine_resolutions(folder, summarise).rename(columns={"delta": "balance_delta"})


def load_published_balance(folder):
    """Return averages of the readings that became public during each 15-minute period."""

    def summarise(paths):
        tables = []
        for path in paths:
            readings = read_balance_readings(path)
            length = pd.Timedelta(seconds=reading_seconds(path))
            readings.index += length + config.PUBLISHED_AFTER_PERIOD["balance_delta"]
            tables.append(readings)
        readings = pd.concat(tables)
        # How often TenneT was buying upward or downward power.
        readings["up_share"] = readings["up_price"].notna().astype(float)
        readings["down_share"] = readings["down_price"].notna().astype(float)
        return readings.resample("15min").mean()

    return combine_resolutions(folder, summarise).add_prefix("published_")


def combine_resolutions(folder, summarise):
    """Summarise the 12-second and one-minute files, using 12-second data where we have it."""
    paths = set(Path(folder).glob("*.csv"))
    high_res = set(Path(folder).glob("*high_res*.csv"))
    table = summarise(sorted(paths - high_res))
    if high_res:
        newer = summarise(sorted(high_res))
        older = table[~table.index.isin(newer.index)]
        table = pd.concat([older, newer]).sort_index()
    return table
