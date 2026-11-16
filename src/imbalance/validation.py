"""Test forecasts on months they were not trained on, and score them."""

import numpy as np
import pandas as pd

from imbalance import config
from imbalance.publication import public_from


def walk_forward(data, forecasters):
    """Forecast each test month using only results that were public before it started.

    `forecasters` maps a name to a function that takes (past, future) and returns forecasts.
    """
    public = public_from("settlement_price", data.index)
    test = data[data.index >= config.TEST_START]
    months = test.index.tz_convert(config.LOCAL_TZ).strftime("%Y-%m")

    forecasts = []
    for _, future in test.groupby(months):
        past = data[public <= future.index[0] - config.DECISION_LEAD]
        future = future.drop(columns="target")
        forecasts.append(
            pd.DataFrame({name: make(past, future) for name, make in forecasters.items()})
        )
    return pd.concat(forecasts)


def log_loss(target, forecast):
    """Return the penalty for each forecast. Lower is better."""
    return -np.log(forecast.where(target == 1, 1 - forecast))


def improvement(loss, baseline_loss, block_days=5, samples=2000):
    """Return the average drop in loss compared with a baseline, and its 95% interval.

    Neighbouring periods are alike, so the interval comes from resampling whole blocks of days.
    """
    gain = baseline_loss - loss
    block = (gain.index - gain.index[0]) // pd.Timedelta(days=block_days)
    blocks = gain.groupby(block).agg(["sum", "count"]).to_numpy()

    random = np.random.default_rng(0)
    picks = random.integers(0, len(blocks), (samples, len(blocks)))
    totals = blocks[picks].sum(axis=1)
    low, high = np.quantile(totals[:, 0] / totals[:, 1], [0.025, 0.975])
    return gain.mean(), low, high
