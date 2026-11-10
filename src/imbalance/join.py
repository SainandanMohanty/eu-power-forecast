"""Put all sources on one 15-minute UTC timeline."""

import json
from pathlib import Path

import pandas as pd

from imbalance import config
from imbalance.tennet import load_balance_delta, load_settlement_prices

PRICE_AND_FORECASTS = [
    "day_ahead_price",
    "load_forecast",
    "solar_forecast",
    "wind_onshore_forecast",
    "wind_offshore_forecast",
]


def study_timeline():
    """Return the UTC start of every 15-minute period in the study."""
    local = pd.date_range(config.PERIOD_START, config.PERIOD_END, freq="15min", inclusive="left")
    return local.tz_convert("UTC")


def read_energy_charts(folder, name):
    """Read one saved Energy-Charts dataset, by UTC start time."""
    (path,) = Path(folder).glob(f"{name}_*.json")
    reply = json.loads(path.read_text())
    values = reply["price"] if name == "day_ahead_price" else reply["forecast_values"]
    times = pd.to_datetime(reply["unix_seconds"], unit="s", utc=True)
    return pd.DataFrame({name: values}, index=times)


def read_actual_power(folder):
    """Read actual load, solar and wind power (MW), by UTC start time."""
    (path,) = Path(folder).glob("actual_power_*.json")
    reply = json.loads(path.read_text())
    values = {series["name"]: series["data"] for series in reply["production_types"]}
    times = pd.to_datetime(reply["unix_seconds"], unit="s", utc=True)
    columns = {
        "load_actual": values["Load"],
        "solar_actual": values["Solar"],
        "wind_onshore_actual": values["Wind onshore"],
        "wind_offshore_actual": values["Wind offshore"],
    }
    return pd.DataFrame(columns, index=times)


def load_sources(folder="data/raw"):
    """Return every source as its own table."""
    folder = Path(folder)
    sources = {
        "settlement_price": load_settlement_prices(folder / "tennet"),
        "balance_delta": load_balance_delta(folder / "balance_delta"),
        "actual_power": read_actual_power(folder / "energy_charts"),
    }
    for name in PRICE_AND_FORECASTS:
        sources[name] = read_energy_charts(folder / "energy_charts", name)
    return sources


def join_sources(sources):
    """Join the sources on the study timeline. Gaps stay blank; duplicates raise an error."""
    timeline = study_timeline()
    return pd.concat([source.reindex(timeline) for source in sources.values()], axis="columns")
