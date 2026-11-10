"""Download day-ahead prices, forecasts and actual power from Energy-Charts.

Run with: python -m imbalance.download
"""

from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util import Retry

from imbalance import config

URL = "https://api.energy-charts.info/"
FORECAST = {"country": "nl", "forecast_type": "day-ahead"}

# File name -> address and its parameters.
DATASETS = {
    "day_ahead_price": ("price", {"bzn": "NL"}),
    "load_forecast": ("public_power_forecast", FORECAST | {"production_type": "load"}),
    "solar_forecast": ("public_power_forecast", FORECAST | {"production_type": "solar"}),
    "wind_onshore_forecast": (
        "public_power_forecast",
        FORECAST | {"production_type": "wind_onshore"},
    ),
    "wind_offshore_forecast": (
        "public_power_forecast",
        FORECAST | {"production_type": "wind_offshore"},
    ),
    "actual_power": ("public_power", {"country": "nl"}),
}


def download(session, folder):
    """Save each reply as received, with its UTC download time, skipping saved datasets."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    last_day = config.PERIOD_END - timedelta(days=1)
    period = {"start": f"{config.PERIOD_START:%Y-%m-%d}", "end": f"{last_day:%Y-%m-%d}"}

    for name, (path, params) in DATASETS.items():
        if any(folder.glob(f"{name}_*.json")):
            continue
        response = session.get(URL + path, params=params | period, timeout=120)
        response.raise_for_status()
        now = datetime.now(timezone.utc)
        (folder / f"{name}_{now:%Y%m%dT%H%M%SZ}.json").write_bytes(response.content)
        print(f"Saved {name}")


if __name__ == "__main__":
    session = requests.Session()
    # The server is sometimes briefly unavailable or asks us to slow down.
    retry = Retry(total=6, backoff_factor=2, status_forcelist=[429, 503])
    session.mount(URL, HTTPAdapter(max_retries=retry))
    download(session, "data/raw/energy_charts")
