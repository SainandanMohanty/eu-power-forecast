"""Put all sources on one 15-minute UTC timeline."""

import json
from pathlib import Path

import pandas as pd

from imbalance import config
from imbalance.download import DATASETS
from imbalance.tennet import load_settlement_prices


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


def load_sources(tennet="data/raw/tennet", energy_charts="data/raw/energy_charts"):
    """Return every source as its own table."""
    sources = {"settlement_price": load_settlement_prices(tennet)}
    for name in DATASETS:
        sources[name] = read_energy_charts(energy_charts, name)
    return sources


def join_sources(sources):
    """Join the sources on the study timeline. Gaps stay blank; duplicates raise an error."""
    timeline = study_timeline()
    return pd.concat([source.reindex(timeline) for source in sources.values()], axis="columns")
