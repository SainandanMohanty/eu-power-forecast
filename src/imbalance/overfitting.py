"""Tools to check whether the results could come from luck."""

import numpy as np
import pandas as pd

PERIODS_PER_DAY = 96


def shuffle_days(target, random, keep_hours=True):
    """Put whole days in random order. This keeps the daily pattern but breaks other links.

    With keep_hours=False, each day also starts at a random time, so the daily pattern goes too.
    """
    days = random.permutation(target.to_numpy().reshape(-1, PERIODS_PER_DAY))
    if not keep_hours:
        days = [np.roll(day, random.integers(PERIODS_PER_DAY)) for day in days]
    return pd.Series(np.ravel(days), index=target.index)


def make_rule(past, random):
    """Return two random conditions, such as "wind above 2000" and "load below 14000"."""
    features = past.columns.drop("target")
    while True:
        rule = [
            (feature, random.choice(["above", "below"]), past[feature].quantile(random.random()))
            for feature in random.choice(features, 2, replace=False)
        ]
        # Try again if the rule almost never or almost always applies.
        if 0.05 <= rule_applies(rule, past).mean() <= 0.95:
            return rule


def rule_applies(rule, data):
    """Return True where both conditions hold."""
    applies = pd.Series(True, index=data.index)
    for feature, side, limit in rule:
        applies &= data[feature] > limit if side == "above" else data[feature] < limit
    return applies


def rule_forecast(rule, past, future):
    """Forecast how often the target was 1 in the past when the rule did or did not apply."""
    rates = past["target"].groupby(rule_applies(rule, past)).mean()
    return rule_applies(rule, future).map(rates)
