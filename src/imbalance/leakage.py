"""Check that features never use data before it is public."""

import numpy as np

from imbalance import config
from imbalance.publication import public_from

# Which publication rule applies to each column.
COLUMN_SOURCES = {
    "shortage_price": "settlement_price",
    "surplus_price": "settlement_price",
    "day_ahead_price": "day_ahead_price",
    "load_forecast": "load_forecast",
    "solar_forecast": "wind_solar_forecast",
    "wind_onshore_forecast": "wind_solar_forecast",
    "wind_offshore_forecast": "wind_solar_forecast",
    "balance_delta": "balance_delta",
    "load_actual": "actual_power",
    "solar_actual": "actual_power",
    "wind_onshore_actual": "actual_power",
    "wind_offshore_actual": "actual_power",
    "published_delta": "published_balance",
    "published_up_price": "published_balance",
    "published_down_price": "published_balance",
    "published_up_share": "published_balance",
    "published_down_share": "published_balance",
}


def corrupt_unpublished(data, decision_time):
    """Replace every value that was not public at the decision time with random numbers."""
    random = np.random.default_rng(0)
    corrupted = data.copy()
    for column in data:
        unpublished = public_from(COLUMN_SOURCES[column], data.index) > decision_time
        corrupted.loc[unpublished, column] = random.normal(0, 1000, unpublished.sum())
    return corrupted


def find_leaks(build_features, data, times):
    """Return the features that change when unpublished data is corrupted."""
    expected = build_features(data)
    leaks = set()
    for start in times:
        corrupted = corrupt_unpublished(data, start - config.DECISION_LEAD)
        before, after = expected.loc[start], build_features(corrupted).loc[start]
        same = (before == after) | (before.isna() & after.isna())
        leaks.update(same.index[~same])
    return leaks
